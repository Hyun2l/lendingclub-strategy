"""44단계: 팀 검토 문서가 요청한 남은 점검(보고용, test 규칙 불변).

1. 금리 높은 순(모델 없음) 승인 10~90%: 기대수익 순의 '공정한 짝'
2. s > 0 전부 승인(발행월별 승인 수 = s > 0 건수), 같은 건수 무작위와 비교
3. 승인 80%에서 V1 - V2 선별 가치 차이의 90% 구간
방식은 42단계와 같다(발행월 컷, 국채 허들, 무작위 10회, 6개월 블록 부트스트랩).
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from lc import experiment
from lc.config import QS, RESULTS
from lc.portfolio import MonthlyPortfolio, RandomBaseline, block_index, interval_90, random_share, tie_break, top_share

ev = experiment.walk_forward(*experiment.load())
port = MonthlyPortfolio(ev)
months, grp = port.months, port.groups
jit = tie_break(len(ev))
hirate = ev['int_rate'].astype(str).str.strip().str.rstrip('%').astype(float).to_numpy() + jit


def topk(score, k):
    """발행월 m마다 점수 상위 k[m]건을 승인한다."""
    a = np.zeros(len(ev), bool)
    for m in months:
        a[grp[m][np.argsort(-score[grp[m]])[:k[m]]]] = True
    return a


def summary(nm, q, approve, base):
    c = base.compare(approve)
    return {'전략': nm, '승인비율': q, '선별 가치(%p)': c['선별 가치(%p)'], '선별 하한': c['선별 가치 하한'], '선별 상한': c['선별 가치 상한'],
            **{k: c[k] for k in ['Sharpe', '무작위 Sharpe', '차이 하한', '차이 상한', '평균 초과(%p)']}}


rows = []
for q in QS:
    base = RandomBaseline(port, [random_share(ev, q, 500 + k) for k in range(10)])
    rows.append(summary('금리 높은 순', q, top_share(ev, hirate, q), base))
    print('승인', q, flush=True)

v1, v2 = (port.pool(top_share(ev, s, 0.8))[1] for s in [ev['s_er'].to_numpy() + jit, -ev['p'].to_numpy() + jit])
lo, hi = interval_90((v1 - v2)[block_index(len(months))].mean(axis=1))
print(f'80% V1-V2 선별 가치 차이 {100 * (v1 - v2).mean():.3f}%p, 90% 구간 {100 * lo:.3f}~{100 * hi:.3f}')

spos = ev['s_er'].to_numpy() > 0
k = {m: int(spos[grp[m]].sum()) for m in months}
shares = [k[m] / len(grp[m]) for m in months]
base = RandomBaseline(port, [topk(np.random.default_rng(500 + j).random(len(ev)), k) for j in range(10)])
rows.append(summary('s > 0 전부 승인', round(np.mean(shares), 3), spos, base))
print(f's>0 승인 건수 비율: 평균 {np.mean(shares):.3f}, 최소 {min(shares):.3f}, 최대 {max(shares):.3f}')
C = pd.DataFrame(rows)
C.round(4).to_csv(RESULTS / '44_remaining_checks.csv', index=False)
pd.set_option('display.width', 220)
print(C.round(2).to_string(index=False))
