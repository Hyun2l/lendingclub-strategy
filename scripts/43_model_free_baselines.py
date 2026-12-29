"""43단계: 모델 없는 기준선 2개(보고용 비교, test 규칙 불변).

금리 낮은 순, 세부등급(A1, A2, ...) 좋은 순 x 승인 10~90%(발행월 컷, 국채 허들)에 대해
  - 선별 가치(승인 1달러당): 발행월 묶음 초과 IRR - 같은 비율 무작위(10회 평균), 48개월 평균
  - 포트폴리오 Sharpe와 같은 비율 무작위 대비 차이
를 6개월 블록 부트스트랩(2000회, seed 2026, 공통 인덱스) 90% 구간과 함께 낸다.
"""
import _path  # noqa: F401
import pandas as pd
from lc import experiment
from lc.config import QS, RESULTS
from lc.portfolio import MonthlyPortfolio, RandomBaseline, random_share, tie_break, top_share

ev = experiment.walk_forward(*experiment.load())
port = MonthlyPortfolio(ev)
jit = tie_break(len(ev))
sub_grade = pd.Categorical(ev['sub_grade'].astype(str)).codes.astype(float)
assert ev['sub_grade'].astype(str).min() == 'A1'
int_rate = ev['int_rate'].astype(str).str.strip().str.rstrip('%').astype(float).to_numpy()
SCORES = {'금리 낮은 순': -int_rate + jit, '세부등급 좋은 순': -sub_grade + jit}  # 같은 세부등급 안 순서는 무작위(jit)
rows = []
for q in QS:
    base = RandomBaseline(port, [random_share(ev, q, 500 + k) for k in range(10)])
    rows += [{'전략': nm, '승인비율': q, **base.compare(top_share(ev, score, q))} for nm, score in SCORES.items()]
    print('승인', q, experiment.elapsed(), flush=True)
C = pd.DataFrame(rows)
C.round(4).to_csv(RESULTS / '43_model_free_baselines.csv', index=False)
pd.set_option('display.width', 220)
print(C.round(2).to_string(index=False))
for nm in C['전략'].unique():
    s = C[C['전략'] == nm]
    print(f'{nm}: 10~90% 평균 선별 가치 {s["선별 가치(%p)"].mean():.2f}%p, Sharpe 차이 구간 하한>0 비율 {(s["차이 하한"] > 0).sum()}/9')
