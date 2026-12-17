"""
第 9 節的兩張圖，讀 results/losses/<loss>_BUSI_percase.csv（loss_tables_hsam.py 產生）
  losses_all_BUSI.png ：全部 H-SAM 模型一覽（第 8、9 節）。左 = 測試集 130 張，右 = 低分 12 張
  wloss_BUSI.png      ：每種 loss 下 Ψ 加權的效果。左 = 全部 130 張，中 = prominent（Ψ 超過門檻），右 = 低分 12 張；
                        每組左 = 只加 loss、右 = Ψ 加權 + loss，上方 = 差值與 p（Wilcoxon）
用法（本倉庫根目錄）：python hsam_extension/plot_wloss_hsam.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'losses')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'none': '#f47230', 'feature': '#6a4ce2', 'segmentation': '#00b894'}   # 同第 8 節的圖
TYPE = {'tc1': 'feature', 'el1': 'feature', 'star5h': 'feature',
        'focal': 'segmentation', 'tversky': 'segmentation', 'boundary2': 'segmentation'}
NAME = {'tc1': 'rotation consistency', 'el1': 'elastic consistency', 'star5h': 'star shape prior', 'focal': 'Focal',
        'tversky': 'Tversky', 'boundary2': 'Boundary'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})

# 每個模型的逐張 Dice（測試集 130 張）與分組
M, GRP = {}, {}
for L in TYPE:
    f = os.path.join(R, f'{L}_BUSI_percase.csv')
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f, encoding='utf-8-sig')
    for j, x in d.groupby('psi', sort=False):
        x = x.set_index('case')
        M['ctrl'], M['base'], M[f'ctrl_{L}'], M[f'{j}w3n'] = x.ctrl, x.baseline_dice, x['loss'], x.weight
        if x.weight_loss.notna().all():
            M[f'{j}w3n_{L}'] = x.weight_loss
        GRP[j] = dict(prominent=x.prominent == 'yes', low=x.low_dice == 'yes')
LOW = GRP['psi8']['low']


def pstr(p):
    return '' if pd.isna(p) else (f'p = {p:.3f}' if p >= 0.001 else 'p < 0.001')


def pval(a, b):
    return wilcoxon(a, b).pvalue if (np.abs(a - b) > 1e-12).any() else np.nan


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ---------- 圖 1：全部模型一覽 ----------
GROUPS = [['ctrl', 'psi1w3n', 'psi6w3n', 'psi8w3n'], ['ctrl_tc1', 'psi1w3n_tc1', 'psi6w3n_tc1', 'psi8w3n_tc1'],
          ['ctrl_el1', 'psi8w3n_el1'], ['ctrl_star5h', 'psi1w3n_star5h'], ['ctrl_focal'], ['ctrl_tversky', 'psi8w3n_tversky'],
          ['ctrl_boundary2', 'psi8w3n_boundary2']]
rows, y, yy = [], [], 0
for g in GROUPS:
    g = [m for m in g if m in M]
    for m in g:
        rows.append(m); y.append(yy); yy += 1
    yy += 0.6 if g else 0
best = max(M[m].mean() for m in rows)


def info(m):
    w, L = (m.split('_', 1) + [''])[:2] if m != 'ctrl' else ('ctrl', '')
    if m.startswith('psi') and '_' not in m:
        w, L = m, ''
    return w, L


fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.8), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
for ax, low, lo, hi, fmt, title in ((axes[0], False, 0.80, 0.85, '{:.4f}', 'All 130 test images: mean Dice'),
                                    (axes[1], True, 0.0, 0.40, '{:.3f}', 'Hardest 12 images (baseline Dice < 0.5): mean Dice')):
    for yi, m in zip(y, rows):
        w, L = info(m)
        a, c = (M[m][LOW], M['ctrl'][LOW]) if low else (M[m], M['ctrl'])
        v, p = a.mean(), (pval(a.values, c.values) if m != 'ctrl' else np.nan)
        col = COL[TYPE.get(L, 'none')]
        ax.barh(yi, v - lo, left=lo, height=0.72, color=col, alpha=1.0 if w == 'ctrl' else 0.5, zorder=3)
        star = '*' if pd.notna(p) and p < 0.05 else ''
        ax.text(v + (hi - lo) * 0.01, yi, fmt.format(v) + star, va='center', fontsize=8.3, color=INK,
                fontweight='bold' if not low and abs(v - best) < 1e-9 else 'normal')
    ax.axvline((M['ctrl'][LOW] if low else M['ctrl']).mean(), color=INK2, lw=1, ls='--', zorder=4)
    ax.set_xlim(lo, hi)
    ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
    clean(ax)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left')
lab = []
for m in rows:
    w, L = info(m)
    ws = 'control' if w == 'ctrl' else w.replace('psi', 'Ψ').replace('w3n', ' ×3')
    lab.append(ws + (f' + {NAME[L]}' if L else ''))
axes[0].set_yticks(y)
axes[0].set_yticklabels(lab)
axes[0].invert_yaxis()
fig.legend(handles=[Patch(color=COL['none'], label='no extra loss (CE + Dice)'), Patch(color=COL['feature'], label='feature loss (added)'),
                    Patch(color=COL['segmentation'], label='segmentation loss (replaced / added)')],
           loc='lower center', ncol=3, frameon=False, fontsize=8.5)
fig.suptitle(f'All H-SAM models on BUSI: Ψ8 weighting + rotation consistency is best ({M["psi8w3n_tc1"].mean():.4f})\n'
             'dark = control, light = Ψ expert (×3 weighting); dashed = control; * = p < 0.05 vs control (Wilcoxon); last epoch',
             x=0.01, y=0.99, ha='left', va='top', fontsize=10, color=INK)
fig.subplots_adjust(left=0.23, right=0.985, top=0.89, bottom=0.09, wspace=0.08)
fig.savefig(os.path.join(R, 'losses_all_BUSI.png'), dpi=150, facecolor='white')
print('→', os.path.join(R, 'losses_all_BUSI.png'))

# ---------- 圖 2：每種 loss 下 Ψ 加權的效果 ----------
PAIRS = [('no loss', None, 'psi8'), ('rotation\nconsistency', 'tc1', 'psi8'), ('rotation\nconsistency', 'tc1', 'psi1'),
         ('rotation\nconsistency', 'tc1', 'psi6'), ('elastic\nconsistency', 'el1', 'psi8'), ('star\nshape', 'star5h', 'psi1'),
         ('Tversky', 'tversky', 'psi8'), ('Boundary', 'boundary2', 'psi8')]
PAIRS = [p for p in PAIRS if f'{p[2]}w3n' + (f'_{p[1]}' if p[1] else '') in M]
S = pd.read_csv(os.path.join(R, 'summary_BUSI.csv'), encoding='utf-8-sig')   # 平均與 p 用完整精度的彙整表
fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.5))
W = 0.36
for ax, key, title, lo, hi in ((axes[0], 'all', 'All 130 test images', 0.80, 0.86),
                               (axes[1], 'prominent', 'Prominent images (Ψ above the weighting-list threshold)', 0.50, 0.76),
                               (axes[2], 'low_dice', 'Hardest 12 images (baseline Dice < 0.5)', 0.0, 0.42)):
    for i, (lab, L, j) in enumerate(PAIRS):
        r = S[(S.loss == (L or 'tc1')) & (S.psi == j) & (S.group == key)].iloc[0]
        if L:
            v0, v1, d, p = r.loss_dice, r.weight_loss, r.delta_weight, r.p_weight
        else:                                    # 沒有 loss：對照組 vs Ψ 專家
            v0, v1, d, p = r.ctrl, r.weight, r.delta_weight_noloss, r.p_weight_noloss
        col = COL[TYPE.get(L, 'none')]
        ax.bar(i - W / 2, v0 - lo, W, bottom=lo, color=col, zorder=3)
        ax.bar(i + W / 2, v1 - lo, W, bottom=lo, color=col, alpha=0.5, zorder=3)
        ax.text(i - W / 2, v0 + (hi - lo) * 0.012, f'{v0:.3f}', ha='center', fontsize=7.8, color=INK2)
        ax.text(i + W / 2, v1 + (hi - lo) * 0.012, f'{v1:.3f}', ha='center', fontsize=7.8, color=INK2)
        near = pd.notna(p) and p < 0.1
        ax.text(i, hi - (hi - lo) * 0.02, f'{d:+.3f}\n{pstr(p)}', ha='center', va='top', fontsize=8,
                color=INK if near else INK2, fontweight='bold' if near else 'normal')
    if key != 'prominent':   # prominent 的張數依 Ψ 不同，不畫對照組的線
        ax.axhline(S[(S.group == key)].ctrl.iloc[0], color=INK2, lw=1, ls='--', zorder=4)
    n = int(S[(S.group == key)].n.iloc[0])
    ax.set_xlim(-0.6, len(PAIRS) - 0.4)
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(len(PAIRS)))
    ax.set_xticklabels([f'{lab}\n{j.replace("psi", "Ψ")}' for lab, L, j in PAIRS], fontsize=8.3)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    clean(ax)
    ax.set_title(title + (f' (n = {n})' if key != 'prominent' else ' (n = 52 for Ψ8, 41 for Ψ1, 24 for Ψ6)'), loc='left', fontsize=9.5, color=INK)
    ax.set_ylabel('mean Dice')
fig.legend(handles=[Patch(color=INK2, label='left bar = loss only (no weighting; "no loss" = control)'),
                    Patch(color=INK2, alpha=0.5, label='right bar = Ψ ×3 weighting + the same loss'),
                    Patch(color=COL['none'], label='no extra loss'), Patch(color=COL['feature'], label='feature loss'),
                    Patch(color=COL['segmentation'], label='segmentation loss')],
           loc='lower center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
fig.suptitle('Does Ψ weighting help under each loss? Prominent images mostly improve, but none significantly (Tversky closest, p = 0.067)\n'
             'numbers on top = weighting + loss − loss only (Wilcoxon, bold = p < 0.1); dashed = control (all / hardest panels); last epoch',
             x=0.01, y=0.995, ha='left', va='top', fontsize=10, color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.115, hspace=0.62)
fig.savefig(os.path.join(R, 'wloss_BUSI.png'), dpi=150, facecolor='white')
print('→', os.path.join(R, 'wloss_BUSI.png'))
