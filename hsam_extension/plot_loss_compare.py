"""
報告用的兩張圖（psi-weighted-hsam 第 8、9 節）
  psi_tc_BUSI.png   ：Ψ 加權 × 旋轉一致性（tc1）的 2 × 4：每種加權「只加權」vs「+ 旋轉一致性」
  seg_loss_BUSI.png ：老師指定的三種分割 loss（Focal、Tversky、Boundary）vs 對照組 ctrl
讀 results/analysis/feat_loss_BUSI.csv、seg_loss_BUSI.csv（compare_feat_hsam.py --repo 產生）
用法（本倉庫根目錄）：python hsam_extension/plot_loss_compare.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'analysis')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})


def style(ax, lo, hi):
    ax.set_ylim(lo, hi)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def pstar(p):
    return '' if pd.isna(p) else (f'p = {p:.3f}' if p >= 0.001 else 'p < 0.001')


# ---------- 圖 1：Ψ 加權 × 旋轉一致性 ----------
F = pd.read_csv(os.path.join(R, 'feat_loss_BUSI.csv')).set_index('model')
G = [('no weighting\n(ctrl)', 'ctrl', None), ('Ψ1 convexity\n×3', 'psi1w3n', 'psi1w3n'),
     ('Ψ6 components\n×3', 'psi6w3n', 'psi6w3n'), ('Ψ8 rotation\n×3', 'psi8w3n', 'psi8w3n')]
G = [g for g in G if f'busi_HSAM_{g[1]}' in F.index and f'busi_HSAM_{g[1]}_tc1' in F.index]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
W, C0, C1 = 0.36, '#f9b58e', '#6a4ce2'
ctrl = F.loc['busi_HSAM_ctrl', 'test_dice']
for i, (lab, a, e) in enumerate(G):
    d0, r1 = F.loc[f'busi_HSAM_{a}', 'test_dice'], F.loc[f'busi_HSAM_{a}_tc1']
    p = r1['p_vs_expert'] if e else r1['p_vs_ctrl']
    ax.bar(i - W / 2, d0 - 0.80, W, bottom=0.80, color=C0, zorder=3)
    ax.bar(i + W / 2, r1['test_dice'] - 0.80, W, bottom=0.80, color=C1, zorder=3)
    ax.text(i - W / 2, d0 + 0.0008, f'{d0:.4f}', ha='center', fontsize=8.5, color=INK)
    ax.text(i + W / 2, r1['test_dice'] + 0.0008, f'{r1["test_dice"]:.4f}', ha='center', fontsize=8.5, color=INK,
            fontweight='bold' if r1['test_dice'] == F.test_dice.max() else 'normal')
    sig = pd.notna(p) and p < 0.05
    ax.text(i, 0.8445, f'{r1["test_dice"] - d0:+.4f}\n{pstar(p)}', ha='center', va='bottom', fontsize=8.5,
            color=INK if sig else INK2, fontweight='bold' if sig else 'normal')
ax.axhline(ctrl, color=INK2, lw=1, ls='--', zorder=4)
ax.set_xlim(-0.65, len(G) - 0.35)
ax.set_xticks(range(len(G)))
ax.set_xticklabels([g[0] for g in G])
style(ax, 0.80, 0.852)
ax.set_ylabel('mean Dice, BUSI test set (130 images)')
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=C0, label='weighting only'), Patch(color=C1, label='+ rotation consistency loss (tc1)')],
          loc='lower center', bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False)
ax.set_title('Ψ weighting and rotation consistency stack: Ψ1 and Ψ8 improve significantly\n'
             'numbers above = gain from adding rotation consistency (Wilcoxon vs the same model without it); dashed = control',
             loc='left', fontsize=10, color=INK)
fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.22)
fig.savefig(os.path.join(R, 'psi_tc_BUSI.png'), dpi=150, facecolor='white')
print('→', os.path.join(R, 'psi_tc_BUSI.png'))

# ---------- 圖 2：三種分割 loss ----------
f = os.path.join(R, 'seg_loss_BUSI.csv')
if os.path.exists(f):
    S = pd.read_csv(f).set_index('model')
    M = [('control\n(CE + Dice)', 'ctrl'), ('Focal', 'ctrl_focal'), ('Tversky', 'ctrl_tversky'), ('Boundary', 'ctrl_boundary2')]
    M = [m for m in M if f'busi_HSAM_{m[1]}' in S.index]
    COL = ['#f47230', '#257de0', '#00b894', '#f2a600']
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, col, pcol, lo, hi, fmt, title in (
            (axes[0], 'test_dice', 'p_vs_ctrl', 0.80, 0.85, '{:.4f}', 'All 130 test images: mean Dice'),
            (axes[1], 'low12_dice', 'low12_p_vs_ctrl', 0.0, 0.35, '{:.3f}', 'Hardest 12 images: mean Dice')):
        for i, (lab, m) in enumerate(M):
            r = S.loc[f'busi_HSAM_{m}']
            ax.bar(i, r[col] - lo, 0.6, bottom=lo, color=COL[i], zorder=3)
            ax.text(i, r[col] + (hi - lo) * 0.015, fmt.format(r[col]), ha='center', fontsize=8.5, color=INK)
            if m != 'ctrl':
                ax.text(i, lo + (hi - lo) * 0.03, pstar(r[pcol]), ha='center', fontsize=7.5, color='white')
        ax.axhline(S.loc['busi_HSAM_ctrl', col], color=INK2, lw=1, ls='--', zorder=4)
        ax.set_xticks(range(len(M)))
        ax.set_xticklabels([m[0] for m in M])
        style(ax, lo, hi)
        ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    fig.suptitle('Three segmentation losses change H-SAM by at most ±0.007, none significant\n'
                 'dashed = control; p = Wilcoxon vs control; BUSI test set, last epoch',
                 x=0.01, y=0.99, ha='left', va='top', fontsize=10, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.12, wspace=0.18)
    fig.savefig(os.path.join(R, 'seg_loss_BUSI.png'), dpi=150, facecolor='white')
    print('→', os.path.join(R, 'seg_loss_BUSI.png'))
