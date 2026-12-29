"""51단계(train만, 보고용): 승인비율을 고르는 규칙의 안정성과 연도별 유지. test 규칙(V2 40%)은 그대로.

1. 반으로 나눈 기간(2013-14 <-> 2015-16, 양방향)에서 규칙으로 q를 고르고 다른 반에 적용해 손실(그 반 최고 - 적용값)을 잰다.
   규칙: 최고값 / 평평한 구간 가운데(그 반 최고 - 1 SE 안에 드는 q의 중앙값, 가장 가까운 10% 단위, 동점이면 큰 쪽) / 고정 50%.
   SE는 그 반의 발행월 6개월 블록 부트스트랩 2000회.
2. 발행연도별 V2 40% - 같은 비율 무작위(10회 평균), - 금리 낮은 순 40%.
판정(결정 47절): 양방향 모두 손실이 작은 규칙이 있으면 말하는 방식에만 반영.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from lc import experiment
from lc.config import QS, RESULTS
from lc.portfolio import LoanSharpe, block_index, random_share, tie_break, top_share

log = experiment.Log()
ev = experiment.walk_forward(*experiment.load(), log)
loans = LoanSharpe(ev, experiment.loan_excess(ev, log))
yr = ev['issue_year'].to_numpy()
r, jit = ev['r'].to_numpy(), tie_break(len(ev))
V2 = {q: top_share(ev, -ev['p'].to_numpy() + jit, q) for q in QS}
RND40 = [random_share(ev, 0.4, 500 + k) for k in range(10)]
RATE40 = top_share(ev, -r + jit, 0.4)
HALVES = {'2013-14': np.isin(yr, [2013, 2014]), '2015-16': np.isin(yr, [2015, 2016])}


def half_curve(h):
    m = HALVES[h]
    half = np.unique(loans.month[m])
    index = half[block_index(len(half))]
    sh, se = {}, {}
    for q, a in V2.items():
        sh[q] = loans.value(a, m)
        se[q] = loans.bootstrap(a, index).std()
    return pd.Series(sh), pd.Series(se)


def rules(sh, se):
    qb = sh.idxmax()
    ok = sh.index[sh >= sh[qb] - se[qb]].to_numpy()
    med = np.median(ok)
    grid = np.array(QS)
    dist = np.abs(grid - med)
    plateau = grid[np.flatnonzero(np.isclose(dist, dist.min()))].max()
    return {'최고값': qb, '평평한 구간 가운데': round(float(plateau), 1), '고정 50%': 0.5}, ok


CUR = {h: half_curve(h) for h in HALVES}
rows = []
for src, dst in [('2013-14', '2015-16'), ('2015-16', '2013-14')]:
    ch, ok = rules(*CUR[src])
    sh_d = CUR[dst][0]
    log(f'{src}에서: 최고 {CUR[src][0].idxmax():.0%}, 1 SE 안 q {", ".join(f"{q:.0%}" for q in ok)}')
    for nm, q in ch.items():
        rows.append({'고른 기간': src, '적용 기간': dst, '규칙': nm, '고른 q': q, '적용 Sharpe': sh_d[q],
                     '적용 기간 최고': sh_d.max(), '손실': sh_d.max() - sh_d[q]})
R = pd.DataFrame(rows)
log('\n== 반으로 나눠 고르고 다른 반에 적용\n' + R.round(4).to_string(index=False))
full_rules, full_ok = rules(pd.Series({q: loans.value(a) for q, a in V2.items()}),
                            pd.Series({q: pd.read_csv(RESULTS / '46_sharpe_grid.csv').query("전략 == 'V2 부도확률 낮은 순' and 승인비율 == @q")['SE'].iloc[0] for q in QS}))
log(f'\ntrain 전체: 1 SE 안 q {", ".join(f"{q:.0%}" for q in full_ok)}, 규칙별 선택 {full_rules}')

yrows = []
for Y in experiment.YEARS:
    m = yr == Y
    s2 = loans.value(V2[0.4], m)
    srnd = np.mean([loans.value(a, m) for a in RND40])
    yrows.append({'발행연도': Y, '전체 부도율': ev['bad'].to_numpy()[m].mean(), 'V2 40%': s2, '무작위 40%': srnd,
                  '금리 낮은 순 40%': loans.value(RATE40, m), '전부 승인': loans.value(np.ones(len(ev), bool), m),
                  'V2 - 무작위': s2 - srnd, 'V2 - 금리 낮은 순': s2 - loans.value(RATE40, m)})
Yt = pd.DataFrame(yrows)
log('\n== 발행연도별(40%)\n' + Yt.round(4).to_string(index=False))
log(f'\n총 {experiment.elapsed()}')
R.round(5).to_csv(RESULTS / '51_q_rules.csv', index=False)
Yt.round(5).to_csv(RESULTS / '51_by_year.csv', index=False)
log.save(RESULTS / '51_q_rule_stability.log')
