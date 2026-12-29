"""39단계: test 규칙 v2.2의 선택 규칙(1-SE)을 train에 한 번 적용해 최종 제안을 고른다.

규칙(docs/test_protocol_v2_2.md 3절, 이 계산 전에 커밋):
  후보 = {V1 기대수익 순, V2 부도확률 낮은 순} x 승인 10~90%, 발행월 컷, 국채 허들의 발행월 포트폴리오 Sharpe.
  블록 부트스트랩(6개월, 2000회, seed 2026, 후보 공통 인덱스)으로 SE. S* - SE* 이상인 후보 중 승인비율 최대, 같으면 Sharpe 높은 쪽.
보고: 전부 승인 Sharpe, V3 단순 규칙(도전자), 무작위, 허들 4단계.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from lc import benchmarks, experiment
from lc.config import QS, RESULTS
from lc.portfolio import MonthlyPortfolio, block_index, random_share, sharpe, tie_break, top_share

ev = experiment.walk_forward(*experiment.load())
port = MonthlyPortfolio(ev)
BAA = np.asarray(benchmarks.benchmark(ev, '회사채 BAA'), float)
acc = ev['acc_open_past_24mths'].to_numpy(float)
jit = tie_break(len(ev))
er = ev['s_er'].to_numpy() + jit
lowpd = -ev['p'].to_numpy() + jit

hurdles = {'국채': port.tb, '국채+1%p': port.tb + 0.01, '국채+2%p': port.tb + 0.02, 'BAA': BAA}
BIX = block_index(len(port.months))

rows, series = [], {}
for q in QS:
    for nm, sc in [('V1 기대수익 순', er), ('V2 부도확률 낮은 순', lowpd)]:
        a = top_share(ev, sc, q)
        ps = {hn: port.excess(a, h) for hn, h in hurdles.items()}
        series[(nm, q)] = ps['국채']
        rows.append({'전략': nm, '승인비율': q, 'Sharpe': sharpe(ps['국채']), 'SE': sharpe(ps['국채'][BIX]).std(ddof=1),
                     '평균 초과(%p)': 100 * ps['국채'].mean(), **{f'Sharpe({hn})': sharpe(p) for hn, p in ps.items() if hn != '국채'}})
    print('승인', q, experiment.elapsed(), flush=True)
C = pd.DataFrame(rows)

best = C.loc[C['Sharpe'].idxmax()]
ok = C[C['Sharpe'] >= best['Sharpe'] - best['SE']]
pick = ok.sort_values(['승인비율', 'Sharpe'], ascending=[False, False]).iloc[0]
C['최고와 구분 안 됨'] = C['Sharpe'] >= best['Sharpe'] - best['SE']
C['선택'] = (C['전략'] == pick['전략']) & np.isclose(C['승인비율'], pick['승인비율'])

# 보고용: 전부 승인, 같은 비율 무작위·V3, 선택안과 무작위 차이의 구간
qp = float(pick['승인비율'])
allp = port.excess(np.ones(len(ev), bool))
rnd = np.array([port.excess(random_share(ev, qp, 500 + k)) for k in range(10)])
v3 = {q: port.excess(top_share(ev, -acc + jit, q, ['ym', 'grade'])) for q in QS}
ch = series[(pick['전략'], qp)]
diff_bs = sharpe(ch[BIX]) - np.mean([sharpe(r[BIX]) for r in rnd], axis=0)
diff = sharpe(ch) - np.mean([sharpe(r) for r in rnd])

C.round(4).to_csv(RESULTS / '39_final_choice.csv', index=False)
pd.set_option('display.width', 200)
print('\n== 후보 18개(국채 허들, 발행월 포트폴리오 Sharpe)')
print(C.pivot(index='승인비율', columns='전략', values='Sharpe').round(2).to_string())
print('\nSE:')
print(C.pivot(index='승인비율', columns='전략', values='SE').round(2).to_string())
print(f"\n최고: {best['전략']} {int(best['승인비율'] * 100)}%  Sharpe {best['Sharpe']:.2f}, SE {best['SE']:.2f} -> 기준선 {best['Sharpe'] - best['SE']:.2f}")
print('구분 안 되는 후보:', [(r['전략'], int(round(r['승인비율'] * 100))) for _, r in ok.iterrows()])
print(f"\n최종 제안: {pick['전략']} 승인 {int(round(qp * 100))}%  Sharpe {pick['Sharpe']:.2f}, 평균 초과 {pick['평균 초과(%p)']:.2f}%p")
print('  허들별 Sharpe:', {hn: round(float(pick[f'Sharpe({hn})']), 2) for hn in ['국채+1%p', '국채+2%p', 'BAA']})
print(f'  전부 승인 Sharpe {sharpe(allp):.2f}, 같은 비율 무작위 {np.mean([sharpe(r) for r in rnd]):.2f}')
print(f'  선택안 - 무작위 Sharpe {diff:.2f}, 90% 구간 {np.quantile(diff_bs, 0.05):.2f}~{np.quantile(diff_bs, 0.95):.2f}')
print('  V3 단순 규칙 Sharpe(도전자):', {int(round(q * 100)): round(float(sharpe(s)), 2) for q, s in v3.items()})
