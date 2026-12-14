"""
特徵 loss × Ψ 加權的 2 × 2 比較（H-SAM，BUSI 測試集 130 張，最後一個 epoch）
  ctrl、<expert>（已有）與 ctrl_<tag>、<expert>_<tag>（加特徵 loss）；--expert 預設 psi8w3n（Ψ1 的星形先驗用 psi1w3n）
  Dice = 原始解析度逐張 Dice（同 models_BUSI.csv）；low12 = baseline 測試集 Dice < 0.5 的 12 張（同第 4、5 節）
  p = Wilcoxon 配對檢定；psi8_test_median = 測試集 Ψ8 中位數（加了旋轉一致性，預期會變小）
輸出：每個 --tag 印一個表（還沒訓練的模型略過）；--repo 有給時把所有 --tag 合成一個 <repo>/results/analysis/<--csv>（預設 loss_BUSI.csv，只留必要欄位；loss = 加上或換掉的 loss，loss_type = feature / segmentation）
--tag 可給多個，寫成 tag 或 tag:專家（例如 tc1:psi8w3n star5h:psi1w3n）；沒寫專家時用 --expert
用法（H-SAM 資料夾）：python compare_feat_hsam.py --out ../outputs --tag tc1 [--expert psi8w3n] [--repo ~/桌面/論文/psi-weighted-hsam]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='../outputs')
ap.add_argument('--tag', nargs='+', default=['rot1'])
ap.add_argument('--csv', default='loss_BUSI.csv', help='--repo 時的輸出檔名')
ap.add_argument('--repo', default=None)
ap.add_argument('--expert', default='psi8w3n', help='加權專家：psi8w3n、psi1w3n、psi6w3n')
args = ap.parse_args()
rd = lambda m: pd.read_csv(os.path.join(args.out, f'busi_HSAM_{m}', 'percase_last.csv'), encoding='utf-8-sig').set_index('case')
base = rd('base')
te = base.index[base.split == 'test']
low = te[base.loc[te, 'dice'] < 0.5]


def p(a, b):
    d = a - b
    return wilcoxon(a, b).pvalue if (np.abs(d) > 1e-12).any() else np.nan


def table(tag, E):
    M = {m: rd(m) for m in ('ctrl', E, f'ctrl_{tag}', f'{E}_{tag}')
         if m == 'ctrl' or os.path.exists(os.path.join(args.out, f'busi_HSAM_{m}', 'percase_last.csv'))}   # 還沒訓練的略過
    REF = {'ctrl': None, E: 'ctrl', f'ctrl_{tag}': 'ctrl', f'{E}_{tag}': 'ctrl'}
    EXTRA = {f'{E}_{tag}': E}                                   # 同一個專家，只差特徵 loss
    rows = []
    for m, t in M.items():
        d = t.loc[te, 'dice']
        r = dict(model=f'busi_HSAM_{m}', weighting=f'{E[:4]} x3' if m.startswith(E) else 'none',
                 feature_loss=tag if m.endswith(tag) else 'none', test_dice=d.mean(), low12_dice=d[low].mean(),
                 n_below_05=int((d < 0.5).sum()), n_below_01=int((d < 0.1).sum()),
                 psi8_test_median=t.loc[te, 'psi8_rotation'].median() if 'psi8_rotation' in t else np.nan)
        for lab, ref in (('vs_ctrl', REF[m]), ('vs_expert', EXTRA.get(m))):
            if ref and ref in M:
                b = M[ref].loc[te, 'dice']
                r[f'delta_{lab}'], r[f'p_{lab}'] = (d - b).mean(), p(d, b)
                r[f'low12_delta_{lab}'], r[f'low12_p_{lab}'] = (d[low] - b[low]).mean(), p(d[low], b[low])
        rows.append(r)
    return pd.DataFrame(rows)


pd.set_option('display.width', 250)
ALL = []
for x in args.tag:
    tag, E = x.split(':') if ':' in x else (x, args.expert)
    S = table(tag, E)
    print(f'測試集 {len(te)} 張；low12 = baseline Dice < 0.5 的 {len(low)} 張')
    print(S.round(4).to_string(index=False))
    ALL.append(S)
if args.repo:
    COLS = ['model', 'weighting', 'feature_loss', 'test_dice', 'delta_vs_ctrl', 'p_vs_ctrl', 'delta_vs_expert', 'p_vs_expert',
            'low12_dice', 'low12_delta_vs_ctrl', 'low12_p_vs_ctrl', 'n_below_05', 'psi8_test_median']
    S = pd.concat(ALL).drop_duplicates('model').reindex(columns=COLS)
    S['order'] = (S.feature_loss != 'none').astype(int)
    S = S.sort_values(['order'], kind='stable').drop(columns='order')
    TYPE = {'tc1': 'feature', 'el1': 'feature', 'star5h': 'feature', 'focal': 'segmentation', 'tversky': 'segmentation', 'boundary2': 'segmentation'}
    S = S.rename(columns={'feature_loss': 'loss'})                       # 統一格式：loss = 加上或換掉的 loss，loss_type = 特徵 / 分割
    S.insert(S.columns.get_loc('loss') + 1, 'loss_type', S['loss'].map(lambda v: 'none' if v == 'none' else TYPE.get(v, 'other')))
    f = os.path.join(os.path.expanduser(args.repo), 'results', 'analysis', args.csv)
    S.to_csv(f, index=False, encoding='utf-8-sig', float_format='%.4f')
    print(f'→ {f}')
