"""46단계(선택): test 프로토콜 v2.4의 선택 규칙을 train에 한 번 적용한다.

주 지표: 교수님식 건별 Sharpe. 대출 i의 x_i = 승인이면 (대출별 IRR_i - 국채 tb_i), 거절이면 0(돈은 국채).
         2013~16년 36개월 종결 대출 전체에 걸친 mean(x) / std(x). 대출별 IRR은 수수료 1% 차감(returns.loan_irr).
후보: V1 기대수익 순, V2 부도확률 낮은 순, V4 위험조정 순(s/σ) × 승인비율 10~90%, 그리고 전부 승인(100%). 발행월 컷.
선택: 건별 Sharpe가 가장 큰 후보 하나(소수 넷째 자리 동점이면 승인비율이 큰 쪽). 규칙은 docs/test_protocol_v2_4.md에 먼저 적었다.
보고만: 부트스트랩 SE와 1위와의 짝지은 차이, 같은 비율 무작위 대비, 민감도(국채 재투자 정의, 금액 가중, 포트폴리오 Sharpe),
        안정성(2013~14년으로 고른 후보를 2015~16년에 적용).
p는 30단계와 같은 시점 학습 LightGBM(시드 3개 평균).
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from lc import evaluate, experiment
from lc.config import QS, RESULTS
from lc.portfolio import LoanSharpe, MonthlyPortfolio, random_share, sharpe, sharpe_from_sums, top_share, v2_4_scores

log = experiment.Log()

# ---------- 1. 시점 학습 p, LGD, 점수 ----------
ev = experiment.walk_forward(*experiment.load(), log)
X = experiment.loan_excess(ev, log)             # 주 정의
loans, port = LoanSharpe(ev, X), MonthlyPortfolio(ev)
amount, bad = port.amount, ev['bad'].to_numpy()
X_RE = (ev['fv'].to_numpy() / amount) ** (1 / 3) - 1 - port.tb   # 민감도: 국채 재투자 만기수익률(32단계 정의)
SCORES = v2_4_scores(ev, ev['p'].to_numpy())


def weighted_sharpe(x, w):
    mu = (w * x).sum() / w.sum()
    return mu / np.sqrt((w * (x - mu) ** 2).sum() / w.sum())


# ---------- 2. 후보 28개 ----------
A = {(nm, q): top_share(ev, score, q) for nm, score in SCORES.items() for q in QS}
A[('전부 승인', 1.0)] = np.ones(len(ev), bool)
rows = []
for (nm, q), a in A.items():
    rows.append({'전략': nm, '승인비율': q, '실제 승인비율': a.mean(), '금액 비중': amount[a].sum() / amount.sum(),
                 '건별 Sharpe(주)': loans.value(a),
                 '건별 Sharpe(국채 재투자)': evaluate.loan_sharpe(X_RE, a),
                 '건별 Sharpe(금액 가중)': weighted_sharpe(np.where(a, X, 0.0), amount),
                 '건별 Sharpe(승인만)': sharpe(X[a]),
                 '포트폴리오 Sharpe': sharpe(port.excess(a)),
                 '승인 대출 평균 초과 IRR': X[a].mean(), '승인 부도율': bad[a].mean()})
    log(f'{nm} {q:.0%}: 건별 Sharpe {rows[-1]["건별 Sharpe(주)"]:.4f}')
G = pd.DataFrame(rows)

# 같은 비율 무작위(10회 평균)
RANDOM = {q: [random_share(ev, q, 500 + k) for k in range(10)] for q in QS}
RANDOM[1.0] = [A[('전부 승인', 1.0)]]
G['무작위 건별 Sharpe(10회)'] = [np.mean([loans.value(a) for a in RANDOM[q]]) for q in G['승인비율']]

# ---------- 3. 선택(규칙 고정) ----------
G['_key'] = list(zip(G['건별 Sharpe(주)'].round(4), G['승인비율']))
pick_row = G.iloc[max(range(len(G)), key=lambda i: G['_key'].iloc[i])]
PICK = (pick_row['전략'], float(pick_row['승인비율']))
log(f'\n선택: {PICK[0]} {PICK[1]:.0%} (건별 Sharpe {pick_row["건별 Sharpe(주)"]:.4f})')

# ---------- 4. 부트스트랩(보고만) ----------
bs = {k: loans.bootstrap(a) for k, a in A.items()}
bp = bs[PICK]
G['SE'] = [bs[k].std(ddof=1) for k in A]
G['선택안 - 이 후보 95% 하한'] = [np.quantile(bp - bs[k], 0.025) for k in A]
G['선택안과 구분됨'] = G['선택안 - 이 후보 95% 하한'] > 0
if PICK[0] != '전부 승인':
    br = np.mean([loans.bootstrap(a) for a in RANDOM[PICK[1]]], axis=0)
    lo, hi = np.quantile(bp - br, [0.025, 0.975])
    log(f'train 예행: 선택안 - 같은 비율 무작위 = {pick_row["건별 Sharpe(주)"] - pick_row["무작위 건별 Sharpe(10회)"]:.4f}, 95% 구간 ({lo:.4f}, {hi:.4f})')
ba = bs[('전부 승인', 1.0)]
lo, hi = np.quantile(bp - ba, [0.025, 0.975])
log(f'train 예행: 선택안 - 전부 승인 = {pick_row["건별 Sharpe(주)"] - G.iloc[-1]["건별 Sharpe(주)"]:.4f}, 95% 구간 ({lo:.4f}, {hi:.4f})')

# ---------- 5. 안정성(보고만): 2013~14로 고르고 2015~16에 적용 ----------
val = np.array([str(m)[:4] in ('2013', '2014') for m in loans.months])
sv = {k: sharpe_from_sums(*(s[val].sum() for s in loans.month_sums(a))) for k, a in A.items()}
so = {k: sharpe_from_sums(*(s[~val].sum() for s in loans.month_sums(a))) for k, a in A.items()}
pk = max(sv, key=lambda k: (round(sv[k], 4), k[1]))
rank_o = sorted(so, key=lambda k: -so[k]).index(pk) + 1
log(f'안정성: 2013~14로 고르면 {pk[0]} {pk[1]:.0%} (검증 {sv[pk]:.4f}) → 2015~16 {so[pk]:.4f}, 28개 중 {rank_o}위'
    f' | 전체 선택안의 2015~16 값 {so[PICK]:.4f}')
S = pd.DataFrame([{'전략': k[0], '승인비율': k[1], '2013~14 건별 Sharpe': sv[k], '2015~16 건별 Sharpe': so[k]} for k in A])

# ---------- 6. 저장 ----------
G = G.drop(columns='_key')
G.round(5).to_csv(RESULTS / '46_sharpe_grid.csv', index=False)
S.round(5).to_csv(RESULTS / '46_stability.csv', index=False)
pd.DataFrame([{'전략': PICK[0], '승인비율': PICK[1], '건별 Sharpe': pick_row['건별 Sharpe(주)'],
               '무작위 건별 Sharpe': pick_row['무작위 건별 Sharpe(10회)'], 'SE': G.loc[(G['전략'] == PICK[0]) & (G['승인비율'] == PICK[1]), 'SE'].iloc[0],
               '포트폴리오 Sharpe': pick_row['포트폴리오 Sharpe'], '금액 비중': pick_row['금액 비중']}]).round(5).to_csv(RESULTS / '46_pick.csv', index=False)
pd.set_option('display.width', 250)
piv = G.pivot(index='승인비율', columns='전략', values='건별 Sharpe(주)')
log('\n== 건별 Sharpe(주 정의) 승인비율 × 전략\n' + piv.round(4).to_string())
log('\n== 민감도: 국채 재투자 정의\n' + G.pivot(index='승인비율', columns='전략', values='건별 Sharpe(국채 재투자)').round(4).to_string())
log('\n== 민감도: 포트폴리오 Sharpe\n' + G.pivot(index='승인비율', columns='전략', values='포트폴리오 Sharpe').round(3).to_string())
log(f'\n총 {experiment.elapsed()}')
log.save(RESULTS / '46_sharpe_v2_4.log')
