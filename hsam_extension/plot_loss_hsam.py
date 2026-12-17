"""
第 8 節的圖，讀 results/analysis/loss_BUSI.csv（compare_feat_hsam.py --repo 產生）
  （全部模型一覽 loss_BUSI.png 改由 plot_wloss_hsam.py 畫）
  psi_tc_BUSI.png ：Ψ 加權 × 旋轉一致性（tc1）：每種加權「只加權」vs「+ 旋轉一致性」
用法（本倉庫根目錄）：python hsam_extension/plot_loss_hsam.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'analysis')
S = pd.read_csv(os.path.join(R, 'loss_BUSI.csv'), encoding='utf-8-sig')
S['m'] = S.model.str.replace('busi_HSAM_', '', regex=False)
S = S.set_index('m')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'none': '#f47230', 'feature': '#6a4ce2', 'segmentation': '#00b894'}
NAME = {'none': '', 'tc1': 'rotation consistency', 'el1': 'elastic consistency', 'star5h': 'star shape prior',
        'focal': 'Focal', 'tversky': 'Tversky', 'boundary2': 'Boundary'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def pstr(p):
    return '' if pd.isna(p) else (f'p = {p:.3f}' if p >= 0.001 else 'p < 0.001')


# 圖 1（全部模型一覽 loss_BUSI.png）改由 plot_wloss_hsam.py 畫，包含第 9 節的模型

# ---------- 圖 2：Ψ 加權 × 旋轉一致性 ----------
G = [('no weighting\n(control)', 'ctrl', False), ('Ψ1 convexity\n×3', 'psi1w3n', True),
     ('Ψ6 components\n×3', 'psi6w3n', True), ('Ψ8 rotation\n×3', 'psi8w3n', True)]
G = [g for g in G if g[1] in S.index and f'{g[1]}_tc1' in S.index]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
W, C0, C1 = 0.36, '#f9b58e', COL['feature']
for i, (lab, a, expert) in enumerate(G):
    d0, r1 = S.loc[a, 'test_dice'], S.loc[f'{a}_tc1']
    p = r1['p_vs_expert'] if expert else r1['p_vs_ctrl']
    ax.bar(i - W / 2, d0 - 0.80, W, bottom=0.80, color=C0, zorder=3)
    ax.bar(i + W / 2, r1['test_dice'] - 0.80, W, bottom=0.80, color=C1, zorder=3)
    ax.text(i - W / 2, d0 + 0.0008, f'{d0:.4f}', ha='center', fontsize=8.5, color=INK)
    ax.text(i + W / 2, r1['test_dice'] + 0.0008, f'{r1["test_dice"]:.4f}', ha='center', fontsize=8.5, color=INK,
            fontweight='bold' if r1['test_dice'] == S.test_dice.max() else 'normal')
    sig = pd.notna(p) and p < 0.05
    ax.text(i, 0.8445, f'{r1["test_dice"] - d0:+.4f}\n{pstr(p)}', ha='center', va='bottom', fontsize=8.5,
            color=INK if sig else INK2, fontweight='bold' if sig else 'normal')
ax.axhline(S.loc['ctrl', 'test_dice'], color=INK2, lw=1, ls='--', zorder=4)
ax.set_xlim(-0.65, len(G) - 0.35)
ax.set_xticks(range(len(G)))
ax.set_xticklabels([g[0] for g in G])
ax.set_ylim(0.80, 0.852)
ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
clean(ax)
ax.set_ylabel('mean Dice, BUSI test set (130 images)')
ax.legend(handles=[Patch(color=C0, label='weighting only'), Patch(color=C1, label='+ rotation consistency loss (tc1)')],
          loc='lower center', bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False)
ax.set_title('Ψ weighting and rotation consistency stack: Ψ1 and Ψ8 improve significantly\n'
             'numbers above = gain from adding rotation consistency (Wilcoxon vs the same model without it); dashed = control',
             loc='left', fontsize=10, color=INK)
fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.22)
fig.savefig(os.path.join(R, 'psi_tc_BUSI.png'), dpi=150, facecolor='white')
print('→', os.path.join(R, 'psi_tc_BUSI.png'))
