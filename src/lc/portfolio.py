"""승인 규칙, 발행월 포트폴리오, 블록 부트스트랩. 30~52단계가 함께 쓴다."""
import numpy as np
from sklearn.metrics import roc_auc_score

from . import evaluate, returns
from .config import FEE

BLOCK = 6      # 부트스트랩 블록(발행월 수)
DRAWS = 2000


def tie_break(n):
    """점수가 같은 대출의 순서를 정하는 아주 작은 무작위 값."""
    return np.random.default_rng(11).random(n) * 1e-6


def top_share(ev, score, q, by='ym'):
    """by로 묶은 대출마다 점수 상위 q를 승인한다. 점수가 없는 대출은 승인하지 않는다."""
    approve = np.zeros(len(ev), bool)
    for ix in ev.groupby(by, observed=True).indices.values():
        ix = ix[~np.isnan(score[ix])]
        if len(ix):
            approve[ix] = score[ix] >= np.quantile(score[ix], 1 - q)
    return approve


def random_share(ev, q, seed, by='ym'):
    return top_share(ev, np.random.default_rng(seed).random(len(ev)), q, by)


def sharpe(x):
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1)


def block_index(n, rng=None):
    """길이 n인 시계열의 이동 블록 부트스트랩 위치(DRAWS x n). 같은 rng면 모든 후보가 같은 달을 뽑아 짝지은 비교가 된다."""
    rng = rng or np.random.default_rng(2026)
    starts = rng.integers(0, max(1, n - BLOCK + 1), size=(DRAWS, int(np.ceil(n / BLOCK))))
    index = (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]
    return np.minimum(index, n - 1)


class MonthlyPortfolio:
    """발행월마다 승인한 대출을 한 묶음으로 보고, 거절한 돈은 국채에 둔 포트폴리오."""

    def __init__(self, ev):
        self.ev = ev
        self.groups = ev.groupby('ym').indices
        self.months = sorted(self.groups)
        self.amount = ev['funded_amnt'].to_numpy(float)
        self.tb = ev['tb'].to_numpy(float)

    def pool(self, approve, hurdle=None):
        """발행월별 (승인 금액 비중, 승인 묶음 IRR - 허들). 허들은 대출별 배열이고 기본은 국채다."""
        hurdle = self.tb if hurdle is None else hurdle
        weight, excess = [], []
        for m in self.months:
            ix = self.groups[m]
            sel = ix[approve[ix]]
            weight.append(self.amount[sel].sum() / self.amount[ix].sum())
            excess.append(returns.pooled_irr(self.ev.iloc[sel], fee=FEE) - hurdle[ix].mean() if len(sel) else 0.0)
        return np.array(weight), np.array(excess)

    def excess(self, approve, hurdle=None):
        """발행월별 포트폴리오 초과수익 = 비중 x (승인 묶음 IRR - 허들)."""
        weight, excess = self.pool(approve, hurdle)
        return weight * excess

    def reinvested_excess(self, approve):
        """받은 돈을 국채로 만기까지 재투자한 수익률로 잰 발행월별 포트폴리오 초과수익(36개월 대출)."""
        value = self.ev['fv'].to_numpy(float)
        out = []
        for m in self.months:
            ix = self.groups[m]
            sel = ix[approve[ix]]
            weight = self.amount[sel].sum() / self.amount[ix].sum()
            r = (value[sel].sum() / self.amount[sel].sum()) ** (12 / 36) - 1 if len(sel) else 0.0
            out.append(weight * (r - self.tb[ix].mean()))
        return np.array(out)


def interval_90(x):
    return np.quantile(x, 0.05), np.quantile(x, 0.95)


class RandomBaseline:
    """같은 비율로 무작위 승인한 포트폴리오들과의 비교(42~44단계). 차이의 90% 구간은 6개월 블록 부트스트랩."""

    def __init__(self, port, approvals):
        self.port, self.index = port, block_index(len(port.months))
        pools = [port.pool(a) for a in approvals]
        self.pool = np.mean([r for _, r in pools], axis=0)
        excess = [w * r for w, r in pools]
        self.sharpe = np.mean([sharpe(x) for x in excess])
        self.sharpe_boot = np.mean([sharpe(x[self.index]) for x in excess], axis=0)

    def compare(self, approve):
        weight, pool = self.port.pool(approve)
        excess, selection = weight * pool, pool - self.pool   # 선별 가치는 승인한 1달러당 값이라 비중을 곱하지 않는다
        sel_lo, sel_hi = interval_90(selection[self.index].mean(axis=1))
        gap_lo, gap_hi = interval_90(sharpe(excess[self.index]) - self.sharpe_boot)
        return {'선별 가치(%p)': 100 * selection.mean(), '선별 가치 하한': 100 * sel_lo, '선별 가치 상한': 100 * sel_hi,
                '선별 양수 달': (selection > 0).mean(), 'Sharpe': sharpe(excess), '무작위 Sharpe': self.sharpe,
                'Sharpe 차이': sharpe(excess) - self.sharpe, '차이 하한': gap_lo, '차이 상한': gap_hi,
                '평균 초과(%p)': 100 * excess.mean(), '표준편차(%p)': 100 * excess.std(ddof=1)}


class LoanSharpe:
    """건별 Sharpe: 승인한 대출은 초과수익, 거절한 대출은 0으로 두고 대출 전체에서 평균 / 표준편차."""

    def __init__(self, ev, excess):
        self.excess = excess
        self.groups = ev.groupby('ym').indices
        self.months = np.array(sorted(self.groups))
        self.month = np.searchsorted(self.months, ev['ym'].to_numpy())

    def value(self, approve, rows=slice(None)):
        return evaluate.loan_sharpe(self.excess[rows], approve[rows])

    def month_sums(self, approve):
        """발행월별 (Σx, Σx², 건수). 대출을 다시 읽지 않고 달 묶음을 다시 뽑을 수 있다."""
        x, n = np.where(approve, self.excess, 0.0), len(self.months)
        return np.bincount(self.month, x, n), np.bincount(self.month, x * x, n), np.bincount(self.month, minlength=n).astype(float)

    def bootstrap(self, approve, index=None):
        """발행월을 블록으로 다시 뽑은 건별 Sharpe."""
        index = block_index(len(self.months)) if index is None else index
        return sharpe_from_sums(*(s[index].sum(1) for s in self.month_sums(approve)))


def within_month_auc(ev, p):
    """그달 안의 순서만 본 AUC의 평균(같은 달에서 고르는 규칙이라 달 사이의 순서는 쓰이지 않는다)."""
    bad = ev['bad'].to_numpy()
    return float(np.mean([roc_auc_score(bad[ix], p[ix]) for ix in ev.groupby('ym').indices.values() if 0 < bad[ix].sum() < len(ix)]))


def sharpe_from_sums(total, squares, n):
    mean = total / n
    return mean / np.sqrt((squares - total * total / n) / (n - 1))


def v2_4_scores(ev, p):
    """test 규칙 v2.4의 점수 세 가지(높을수록 먼저 승인)."""
    r, lgd, tb, jit = ev['r'].to_numpy(), ev['lgd'].to_numpy(), ev['tb'].to_numpy(), tie_break(len(ev))
    return {'V1 기대수익 순': evaluate.expected_excess(p, r, lgd, tb) + jit,
            'V2 부도확률 낮은 순': -p + jit,
            'V4 위험조정 순': evaluate.risk_adjusted_score(p, r, lgd, tb) + jit}
