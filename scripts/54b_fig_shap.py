"""54b단계(그림): 54단계 SHAP 값으로 점그림을 그린다.
사용: python scripts/54b_fig_shap.py results/54_shap.npz docs/notes/final_report/fig/fig_shap.png"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
fm.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
plt.rcParams['font.family'] = 'Apple SD Gothic Neo'; plt.rcParams['axes.unicode_minus'] = False
z = np.load(sys.argv[1], allow_pickle=True)
C, M, F, V, CAT = z['contrib'], z['meanabs'], list(z['feats']), z['vals'], z['iscat']
K = {'r': '금리', 'annual_inc': '연소득', 'dti': '부채비율', 'addr_state': '거주 주', 'earliest_cr_line': '첫 신용계좌 개설 연도',
     'term_m': '만기', 'purpose': '대출 목적', 'loan_amnt': '대출 금액', 'sub_grade': '세부등급',
     'mo_sin_old_rev_tl_op': '가장 오래된 리볼빙 계좌 경과', 'revol_util': '리볼빙 사용률', 'fico_range_low': 'FICO 점수',
     'acc_open_past_24mths': '최근 24개월 개설 계좌', 'home_ownership': '주거 형태', 'emp_length': '근속 연수',
     'inq_last_6mths': '최근 6개월 신용조회', 'mort_acc': '모기지 계좌 수', 'bc_open_to_buy': '카드 잔여 한도',
     'tot_hi_cred_lim': '총 신용 한도', 'avg_cur_bal': '평균 잔액', 'installment': '월 상환액', 'num_tl_op_past_12m': '최근 12개월 개설 계좌',
     'total_bc_limit': '카드 총 한도', 'revol_bal': '리볼빙 잔액', 'verification_status': '소득 확인 여부', 'emp_title': '직업', 'mths_since_recent_bc': '최근 카드 개설 후 경과'}
order = [j for j in np.argsort(-M) if F[j] != 'term_m'][:12]
print([(F[j], round(M[j], 3)) for j in order])
cmap = LinearSegmentedColormap.from_list('bw', ['#1F5FC4', '#C9C9D6', '#D6452B'])
fig, ax = plt.subplots(figsize=(10, 6.6), dpi=144)
rng = np.random.default_rng(0)
for row, j in enumerate(order):
    y0 = len(order) - 1 - row; x = C[:, j]
    b = np.round(x / 0.02).astype(int); off = np.zeros(len(x))
    for u in np.unique(b):
        ii = np.where(b == u)[0]; n = len(ii)
        off[ii] = (rng.permutation(n) - n / 2) / max(n, 1) * min(0.8, n / 400)
    if CAT[j] or np.all(np.isnan(V[:, j])):
        ax.scatter(x, y0 + off, s=3, color='#9A9A9A', alpha=0.6, lw=0)
    else:
        v = V[:, j]; ok = ~np.isnan(v)
        lo, hi = np.nanpercentile(v, [5, 95]); c = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        ax.scatter(x[~ok], y0 + off[~ok], s=3, color='#9A9A9A', alpha=0.6, lw=0)
        ax.scatter(x[ok], y0 + off[ok], s=3, c=c[ok], cmap=cmap, vmin=0, vmax=1, alpha=0.75, lw=0)
ax.axvline(0, color='#666666', lw=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([{'r': 'int_rate'}.get(F[j], F[j]) for j in order][::-1], fontsize=11)
ax.set_xlabel('SHAP (부도 로그오즈 기여, 오른쪽일수록 위험 ↑)', fontsize=11)
ax.set_xlim(-0.8, 1.0)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.grid(axis='x', color='#EEEEEE', lw=0.8); ax.set_axisbelow(True)
sm = plt.cm.ScalarMappable(cmap=cmap); cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, ticks=[0, 1])
cb.ax.set_yticklabels(['낮음', '높음'], fontsize=10, rotation=0); cb.set_label('변수 값 (회색: 범주형·결측)', fontsize=10); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=144)
