import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_extraction.text import CountVectorizer


def read(name):
    df = pd.read_csv(Path('data') / f'{name}.csv', dtype=str, keep_default_na=False)
    if name == "train":
        df = df.drop_duplicates().drop_duplicates('chat_id', keep=False)
        df = df.reset_index(drop=True)
    assert df.chat_id.is_unique and df.chat_id.ne('').all()
    df['messages'] = df.payload.map(json.loads)
    return df



raw = pd.read_csv('data/train.csv', dtype=str, keep_default_na=False)
print('Строк train:', len(raw), 'Полных дублей:', raw.duplicated().sum())
print('Конфликтов:', raw.groupby('chat_id').target.nunique().gt(1).sum())
tr, va, te = map(read, ['train', 'val', 'test'])
assert len(set(tr.chat_id) | set(va.chat_id) | set(te.chat_id)) == len(tr)+len(va)+len(te)
for name, df in [('train', tr), ('val', va), ('test', te)]:
    tab = df.groupby('vertical').size().to_frame('rows')
    if 'target' in df:
        tab['prices'] = df.target.ne('NONE').groupby(df.vertical).sum()
        tab['share'] = (tab.prices / tab.rows).round(3)
    print(name, len(df))
    print(tab)
y = tr.target[tr.target.ne('NONE')]
print('Цен:', len(y), 'Только цифры:', y.str.isdigit().sum())
print('Цена встречается у покупателя:', sum(
    any(not m['side'] and r.target in m['text'] for m in r.messages)
    for r in tr.itertuples() if r.target != 'NONE'))


num = r"\d+(?:[ \u00a0\u202f]\d{3}(?!\d)|[.,'’]\d+)*"
unit = r'миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тысяч[аиу]?|тыщ[аиу]?|тыс|т\.? *р\.?|т|кк?|k|м'
rub = r'руб(?:лей|ля|ль)?|р|₽|\$|€'
words = (r'один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтора|'
         r'двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|'
         r'сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|'
         r'тысяч[ауи]?|миллион(?:а|ов)?|лям|сотку|полтинник')
millions = r'миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|м'
compound = rf'(?:{num}\s*(?:{millions})|(?<!\w)миллион|(?<!\w)лям)\s+\d{{1,3}}(?!\d)(?:\s*(?:тысяч|тыс|т)\b)?'
price = re.compile(
    rf'(?:{compound}|{num}(?:\s*(?:{unit})(?![а-яёa-z]))?|(?<!\w)(?:{words})(?: +(?:{words}))*\b)'
    rf'(?:\.?\s*(?:{rub})(?![а-яёa-z]))?', re.I)
hidden = re.compile(r'<[^<>]+>')


def clean(s):
    return re.sub(r'\d+', ' NUM ', hidden.sub(' ', s).lower().replace('ё', 'е'))



for example, expected in [('За 12,5к?', ['12,5к']), ('миллион 100', ['миллион 100']),
                          ('500-600т', ['500', '600т']), ('13 тысяч', ['13 тысяч'])]:
    assert price.findall(example) == expected


signals = (
    'бюджет', 'макс|потолок|предел', 'готов|могу|можем', 'заб[еи]|возьм|беру|купл|выкуп',
    'отда|отд[аеё]|продад|уступ|отпуст', 'предл|дам|даю|дади|дава', 'рассмотр|рассматр',
    'интерес|актуаль', 'устро|соглас|подойд|получится|пойдет', 'налич|налом|на руках|есть',
    'сегодня|завтра|сразу|сейчас|приед|подъед', 'цен[ауые]|стои|сколько|почем|прайс',
    'скид|скин|сброс|уступи|торг', 'доплат|обмен|меняю', 'достав|пересыл|авито',
    'дорог|дешев|меньше|больше|ниже', 'плат|оплат|сумм|денег|рассчит',
    'времен|час|минут|год|лет|дней|метр|кил|размер|штук', 'нет|мало|низк|отказ|не готов',
    'соток|сотк|квадрат|комнат|этаж|км|пробег|куб|лошад|объем|месяц|сутки',
    'вписа|улож|рассчитыва|потян|позволить|располага|средств|искал|ищу|хочу|хотел',
    'ваша цена|сколько хотите|ваши предложения|ваш бюджет|предлагаете|за сколько',
    'спасибо|извин|удачи|хорошего|увы|сорри|к сожалению|откаж|не интерес',
    'объявлен|указа|написан|выстав|было|купил|брала|брал|покупал|предлагают',
    'край|последн|миним|окончат', 'скину|отдам|продам|готов отдать'
)
patterns = [re.compile(s) for s in signals]


def candidates(df):
    rows = []
    for row in df.itertuples():
        chat = row.messages
        found = []
        for i, msg in enumerate(chat):
            if msg['side']:
                continue
            s = msg['text']
            masked = hidden.sub(lambda m: ' ' * len(m[0]), s)
            for m in price.finditer(masked):
                if '<' not in s[m.start():m.end()]:
                    found.append((i, m.start(), m.end(), m[0]))
        values = [x[-1] for x in found]
        for j, (i, a, b, val) in enumerate(found):
            s = chat[i]['text']
            left, right = clean(s[:a]), clean(s[b:])
            prev = clean(chat[i-1]['text']) if i else ''
            nxt = clean(chat[i+1]['text']) if i+1 < len(chat) else ''
            digits = re.sub(r'\D', '', val)
            x = int(digits[:12] or 0)
            tail = re.sub(r'[\d.,\s]', '', val.lower())
            near = left[-45:] + ' @ ' + right[:45]
            feats = [
                *[bool(p.search(part)) for part in (near, prev, nxt) for p in patterns],
                *[bool(re.search(r'\b'+w+r'\s*$', left)) for w in
                  ('за','до','по','от','на','в','и','есть','давайте','только','около')],
                bool(re.match(r'\s*(?:см|км|шт|кг|год|лет|дн|час|мин|%|:|мм)', right)),
                bool(re.search(r'за\s*$', left)) and '?' in right,
                len(left.split()), len(right.split()),
                i, len(chat)-1-i, len(chat), j, len(found)-1-j, len(found),
                len(s), len(left.strip()), len(right.strip()), len(digits), x,
                x % 10, x % 100, len(digits)-len(digits.rstrip('0')), 1900 <= x <= 2035,
                len(tail), '.' in val, ',' in val, ' ' in val, '₽' in val,
                values.count(val), '?' in s, '?' in right[:4], len(prev), len(nxt),
                i > 0 and chat[i-1]['side'], i+1 < len(chat) and chat[i+1]['side'],
                any(t['side'] and val in t['text'] for t in chat[:i]),
                any(t['side'] and val in t['text'] for t in chat[i+1:]),
                bool(re.search(r'NUM\s*[-\u2013\u2014]\s*$', left)),
                bool(re.match(r'\s*[-\u2013\u2014]\s*NUM', right)),
                *[row.vertical == v for v in ('Goods','Realty','Services','Transport')]
            ]
            ctx = f'{left[-100:]} @ {right[:100]}'
            doc = ' '.join(prefix+w for prefix, part in
                           [('l',left[-60:]), ('r',right[:60]), ('p',prev[-100:]), ('n',nxt[:100])]
                           for w in re.findall(r'\w+|[?!%+:]', part))
            rows.append((row.chat_id, val, val == getattr(row, 'target', None),
                         feats, ctx, doc+' unit'+tail))
    return pd.DataFrame(rows, columns=['chat_id','value','label','features','context','doc'])


a, b, c = map(candidates, [tr, va, te])
for name, df, k in [('train', tr, a), ('val', va, b)]:
    hits = k.loc[k.label, 'chat_id'].nunique()
    total = df.target.ne('NONE').sum()
    print(name, 'Найдено:', hits, 'из', total, f'({hits/total:.2%})')
    print('Диалогов с несколькими вариантами:', k.groupby('chat_id').value.nunique().gt(1).sum())


def best(df, c, prob):
    top = c[['chat_id','value']].assign(prob=prob).sort_values('prob', kind='stable')
    return df[['chat_id','vertical']].merge(top.drop_duplicates('chat_id', keep='last'),
                                            how='left', on='chat_id').fillna({'prob':0, 'value':'NONE'})


def score(df, pred):
    t = df.target
    counts = pd.DataFrame(dict(P=pred.ne('NONE'), T=t.ne('NONE'), C=pred.eq(t) & t.ne('NONE')))
    g = counts.groupby(df.vertical).sum()
    g['F1'] = 2*g.C/(g.P+g['T'])
    return g

baseline = best(va, b, np.arange(len(b))).value
base = score(va, baseline)
print(base.round(4))
print('Macro-F1:', round(base.F1.mean(), 4))


def fit_predict(train, test, seeds=(42, 17, 81)):
    blocks = [csr_matrix(np.array(t.features.tolist(), dtype=np.float32)) for t in (train, test)]
    for col, opts in [('doc', dict(min_df=24, max_features=1600)),
                      ('context', dict(analyzer='char', ngram_range=(3, 5), min_df=30, max_features=3200))]:
        vec = CountVectorizer(binary=True, dtype=np.float32, **opts)
        mat = vec.fit_transform(train[col])
        sel = SelectKBest(chi2, k=min(450, mat.shape[1])).fit(mat, train.label)
        blocks[0] = hstack([blocks[0], sel.transform(mat)], format='csr')
        blocks[1] = hstack([blocks[1], sel.transform(vec.transform(test[col]))], format='csr')
    predictions = []
    for seed in seeds:
        clf = CatBoostClassifier(iterations=420, depth=6, learning_rate=0.1, random_seed=seed,
                                 thread_count=5, verbose=False, allow_writing_files=False)
        clf.fit(blocks[0], train.label.astype(int))
        predictions.append(clf.predict_proba(blocks[1])[:, 1])
    return np.mean(predictions, axis=0)



val_prob = fit_predict(a, b)
z = best(va, b, val_prob)
grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
scores = pd.DataFrame({t: score(va, z.value.where(z.prob >= t, 'NONE')).F1 for t in grid}).T
scores['macro'] = scores.mean(axis=1)
threshold = scores['macro'].idxmax()
print(scores.round(4))
print('Порог:', threshold)


pred = z.value.where(z.prob >= threshold, 'NONE')
result = score(va, pred)
print(result.round(4))
print('Macro-F1:', round(result.F1.mean(), 4))
print('Лишняя цена:', (pred.ne('NONE') & va.target.eq('NONE')).sum())
print('Пропуск:', (pred.eq('NONE') & va.target.ne('NONE')).sum())
print('Неверная цена:', (pred.ne('NONE') & va.target.ne('NONE') & pred.ne(va.target)).sum())


full = pd.concat([a, b], ignore_index=True)
test_prob = fit_predict(full, c)
top = best(te, c, test_prob)
answer = te[['chat_id']].copy()
answer['target_price'] = top.value.where(top.prob >= threshold, 'NONE')
answer.to_csv('answer.csv', index=False, encoding='utf-8')
check = pd.read_csv('answer.csv', dtype=str, keep_default_na=False)
assert check.equals(answer) and check.chat_id.equals(te.chat_id)
assert check.chat_id.is_unique and check.target_price.str.strip().ne('').all()
assert all(y == 'NONE' or any(not m['side'] and y in m['text'] for m in chat)
           for y, chat in zip(check.target_price, te.messages))
print('Строк:', len(check), 'Цен:', check.target_price.ne('NONE').sum(),
      'NONE:', check.target_price.eq('NONE').sum())
