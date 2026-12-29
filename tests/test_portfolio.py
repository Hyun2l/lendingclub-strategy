import numpy as np
import pandas as pd
from lc import evaluate, portfolio


def loans():
    """두 발행월, 대출 3건씩. 1,000달러를 빌려 36개월 동안 매달 같은 금액을 다 갚는다."""
    r = np.array([0.06, 0.12, 0.18] * 2)
    inst = 1000 * (r / 12) / (1 - (1 + r / 12) ** -36)
    return pd.DataFrame({'ym': pd.to_datetime(['2015-01-01'] * 3 + ['2015-02-01'] * 3), 'r': r, 'installment': inst,
                         'funded_amnt': 1000.0, 'total_pymnt': inst * 36, 'tau': 36, 'term_m': 36, 'tb': 0.02})


def test_top_share_cuts_each_month_and_skips_missing_scores():
    score = np.array([3.0, 2.0, 1.0, np.nan, 5.0, 4.0])
    assert portfolio.top_share(loans(), score, 0.5).tolist() == [True, True, False, False, True, False]


def test_portfolio_excess_is_weight_times_excess():
    # 2월에는 한 건도 승인하지 않는다: 돈이 모두 국채에 있어 초과수익 0
    port = portfolio.MonthlyPortfolio(loans())
    approve = np.array([True, False, False, False, False, False])
    weight, excess = port.pool(approve)
    assert np.allclose(weight, [1 / 3, 0])
    assert 0.03 < excess[0] < 0.05 and excess[1] == 0      # 6% 대출에서 수수료 1%와 국채 2%를 뺀 값
    assert np.allclose(port.excess(approve), weight * excess)


def test_block_index_draws_runs_of_six_months():
    index = portfolio.block_index(48)
    assert index.shape == (portfolio.DRAWS, 48) and index.min() >= 0 and index.max() <= 47
    assert (np.diff(index[:, :6], axis=1) == 1).all()


def test_month_sums_give_the_same_sharpe_as_the_loans():
    rng = np.random.default_rng(0)
    ev = pd.DataFrame({'ym': pd.to_datetime(['2015-01-01', '2015-02-01', '2015-03-01']).repeat(200)})
    excess, approve = rng.normal(0.01, 0.1, 600), rng.random(600) < 0.4
    loan = portfolio.LoanSharpe(ev, excess)
    same = portfolio.sharpe_from_sums(*(s.sum() for s in loan.month_sums(approve)))
    assert np.isclose(same, evaluate.loan_sharpe(excess, approve))
