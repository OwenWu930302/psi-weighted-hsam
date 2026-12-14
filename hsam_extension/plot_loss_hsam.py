"""
第 8 節（6 種 loss）的兩張圖，讀 results/analysis/loss_BUSI.csv（compare_feat_hsam.py --repo 產生）
  loss_BUSI.png   ：全部模型一覽。左 = 測試集 130 張的平均 Dice，右 = 低分 12 張；顏色 = loss 類型，深色 = 對照組、淺色 = Ψ 專家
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


# ---------- 圖 1：全部模型一覽 ----------
GROUPS = [['ctrl', 'psi1w3n', 'psi6w3n', 'psi8w3n'], ['ctrl_tc1', 'psi1w3n_tc1', 'psi6w3n_tc1', 'psi8w3n_tc1'],
          ['ctrl_el1', 'psi8w3n_el1'], ['ctrl_star5h', 'psi1w3n_star5h'], ['ctrl_focal'], ['ctrl_tversky'], ['ctrl_boundary2']]
rows, y, yy = [], [], 0
for g in GROUPS:
    g = [m for m in g if m in S.index]
    for m in g:
        rows.append(m); y.append(yy); yy += 1
    yy += 0.6 if g else 0
fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
for ax, col, pcol, lo, hi, fmt, title in (
        (axes[0], 'test_dice', 'p_vs_ctrl', 0.80, 0.85, '{:.4f}', 'All 130 test images: mean Dice'),
        (axes[1], 'low12_dice', 'low12_p_vs_ctrl', 0.0, 0.40, '{:.3f}', 'Hardest 12 images (baseline Dice < 0.5): mean Dice')):
    for yi, m in zip(y, rows):
        r = S.loc[m]
        ax.barh(yi, r[col] - lo, left=lo, height=0.72, color=COL[r.loss_type], alpha=0.5 if not m.startswith('ctrl') else 1.0, zorder=3)
        star = '*' if pd.notna(r[pcol]) and r[pcol] < 0.05 else ''
        ax.text(r[col] + (hi - lo) * 0.01, yi, fmt.format(r[col]) + star, va='center', fontsize=8.3, color=INK,
                fontweight='bold' if col == 'test_dice' and r[col] == S.test_dice.max() else 'normal')
    ax.axvline(S.loc['ctrl', col], color=INK2, lw=1, ls='--', zorder=4)
    ax.set_xlim(lo, hi)
    ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
    clean(ax)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left')
lab = []
for m in rows:
    r = S.loc[m]
    w = r.weighting.replace('psi', 'Ψ').replace(' x3', ' ×3') if r.weighting != 'none' else 'control'
    lab.append(f'{w}' + (f' + {NAME[r.loss]}' if r.loss != 'none' else ''))
axes[0].set_yticks(y)
axes[0].set_yticklabels(lab)
axes[0].invert_yaxis()
fig.legend(handles=[Patch(color=COL['none'], label='no extra loss (CE + Dice)'), Patch(color=COL['feature'], label='feature loss (added)'),
                    Patch(color=COL['segmentation'], label='segmentation loss (replaced / added)')],
           loc='lower center', ncol=3, frameon=False, fontsize=8.5)
fig.suptitle(f'Six losses on H-SAM (BUSI): consistency losses help most; Ψ8 weighting + rotation consistency is best ({S.test_dice.max():.4f})\n'
             'dark = control, light = Ψ expert (×3 weighting); dashed = control; * = p < 0.05 vs control (Wilcoxon); last epoch',
             x=0.01, y=0.99, ha='left', va='top', fontsize=10, color=INK)
fig.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.11, wspace=0.08)
fig.savefig(os.path.join(R, 'loss_BUSI.png'), dpi=150, facecolor='white')
print('→', os.path.join(R, 'loss_BUSI.png'))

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
