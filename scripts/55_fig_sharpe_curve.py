"""55단계(그림): 승인 비율별 건별 Sharpe 곡선(보고서 그림). 값은 results/46·test_v2_4에서 옮겨 적었다.
사용: python scripts/55_fig_sharpe_curve.py docs/notes/final_report/fig/fig_curve.png
파일명에 _en이 있으면 영문 라벨로 그린다 (fig_curve_en.png)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
plt.rcParams['font.family'] = 'Apple SD Gothic Neo'
plt.rcParams['axes.unicode_minus'] = False
EN = '_en' in __import__('sys').argv[1]
T = dict(
    band=('30–60%: 40%와 통계적으로 구분 안 됨', '30–60%: not distinguishable from 40%'),
    pd=('부도확률 낮은 순 (train)', 'Lowest default probability (train)'),
    pdt=('부도확률 낮은 순 (test)', 'Lowest default probability (test)'),
    rate=('금리 낮은 순, 모형 없음 (train)', 'Lowest interest rate, no model (train)'),
    rnd=('같은 비율 무작위 (train)', 'Random, same share (train)'),
    all=('전부 승인 (train)', 'Approve all (train)'),
    allx=('전부', 'all'),
    xl=('매달 승인하는 비율 (건수 기준)', 'Share of applications approved each month'),
    yl=('건별 Sharpe', 'Per-loan Sharpe'),
)
t = {k: v[EN] for k, v in T.items()}
x = list(range(1, 10))
v2 = [0.091, 0.112, 0.122, 0.124, 0.122, 0.119, 0.113, 0.103, 0.087]
v2t = [0.085, 0.111, 0.124, 0.126, 0.126, 0.119, 0.113, 0.104, 0.088]
rate = [0.069, 0.085, 0.094, 0.100, 0.103, 0.103, 0.096, 0.089, 0.079]
rnd = [0.020, 0.028, 0.034, 0.039, 0.043, 0.047, 0.051, 0.054, 0.058]
B, O, G = '#1F5FC4', '#E07F2A', '#8C8C8C'
fig, ax = plt.subplots(figsize=(10, 6.38), dpi=144)
ax.axvspan(3, 6, color='#E6ECF6', zorder=0)
ax.text(4.5, 0.004, t['band'], ha='center', va='bottom', fontsize=10, color='#5A6E8C')
ax.plot(x, v2, '-o', color=B, lw=2.4, ms=6, label=t['pd'], zorder=4)
ax.plot(x, v2t, '--', color=B, lw=1.8, label=t['pdt'], zorder=3)
ax.plot(x, rate, '-s', color=O, lw=2.2, ms=5.5, label=t['rate'], zorder=3)
ax.plot(x, rnd, '-^', color=G, lw=2.2, ms=6, label=t['rnd'], zorder=3)
ax.plot([10], [0.061], 'D', color='#333333', ms=8, label=t['all'], zorder=4)
ax.annotate('40%: 0.124 (test 0.126)', xy=(4, 0.1245), xytext=(1.4, 0.139), fontsize=11,
            arrowprops=dict(arrowstyle='-', color='#444444', lw=0.9))
ax.set_xticks(list(range(1, 11)))
ax.set_xticklabels([f'{i*10}%' for i in range(1, 10)] + [t['allx']], fontsize=12)
ax.set_xlim(0.55, 10.45); ax.set_ylim(0, 0.15)
ax.set_yticks([i / 100 for i in range(0, 15, 2)])
ax.set_yticklabels([f'{i/100:.2f}' for i in range(0, 15, 2)], fontsize=12)
ax.set_xlabel(t['xl'], fontsize=12)
ax.set_ylabel(t['yl'], fontsize=12)
ax.grid(axis='y', color='#E5E5E5', lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
h, l = ax.get_legend_handles_labels()
order = [0, 1, 2, 3, 4]
ax.legend([h[i] for i in order], [l[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, -0.15),
          ncol=3, frameon=False, fontsize=10.5, columnspacing=2.2)
fig.tight_layout()
fig.savefig(__import__('sys').argv[1], dpi=144)
