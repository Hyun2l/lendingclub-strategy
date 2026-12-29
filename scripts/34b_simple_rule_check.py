"""34b단계(진단): 34단계 E(등급 안 계좌 개설 적은 순)가 수익·Sharpe 모두 1위로 나온 것이 진짜인가.

의심 1 - 동점: 계좌 개설 수는 정수라 상위 30% 경계값과 같은 대출이 모두 승인되어 실제 승인비율이 30%를 넘을 수 있다.
         포트폴리오 초과수익은 승인 금액 비중 × (묶음 수익률 - 국채)이므로 비중이 크면 수익이 부풀려진다.
         -> 동점을 무작위로 끊어 정확히 q만 승인하고, 실제 승인 금액 비중과 '승인 묶음만의' 초과수익(비중 곱하기 전)을 함께 본다.
의심 2 - 결측: 값이 없는 대출은 승인 대상에서 빠진다. 결측 비율을 보고한다.
판정(사전 고정): 동점을 끊은 뒤에도 승인 묶음 초과수익과 포트폴리오 Sharpe가 기대수익 순보다 높으면 '단순 규칙 우위 유지'.
"""
import _path  # noqa: F401
import numpy as np
from lc import experiment
from lc.portfolio import MonthlyPortfolio, random_share, sharpe, tie_break, top_share

ev = experiment.walk_forward(*experiment.load())
port = MonthlyPortfolio(ev)
ac = ev['acc_open_past_24mths'].to_numpy(float)
print('계좌 개설 결측 비율(2013~16):', round(np.isnan(ac).mean(), 4))
jit = tie_break(len(ev))
P = port.amount
by_grade = ['issue_year', 'grade']
for q in (0.3, 0.5):
    rules = {'단순 규칙(동점 그대로)': top_share(ev, -ac, q, by_grade), '단순 규칙(동점 무작위)': top_share(ev, -ac + jit, q, by_grade),
             '기대수익 순': top_share(ev, ev['s_er'].to_numpy(), q, 'issue_year'), '부도확률 순': top_share(ev, -ev['p'].to_numpy(), q, 'issue_year'),
             '무작위': random_share(ev, q, 100, 'issue_year')}
    print(f'\n== 목표 승인 {int(q * 100)}%')
    for nm, a in rules.items():
        weight, pe = port.pool(a)
        ex = weight * pe
        print(f'{nm}: 실제 승인 건수 비중 {a.mean():.3f}, 금액 비중 {P[a].sum() / P.sum():.3f} | '
              f'포트폴리오 수익 {100 * ex.mean():.2f}%p Sharpe {sharpe(ex):.2f} | 승인 묶음 초과수익 {100 * pe.mean():.2f}%p')
print(f'총 {experiment.elapsed()}')
