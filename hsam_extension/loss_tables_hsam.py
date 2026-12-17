"""
results/losses/：每種 loss 一個逐張 CSV、彙整、困難樣本、方法說明（H-SAM，BUSI 測試集 130 張，last）
  重點：Ψ 門檻挑出來的影像（prominent）在加權後有沒有變好
  <loss>_BUSI_percase.csv：一列 = 一個 Ψ × 一張測試影像
      psi           用哪個 Ψ 的加權（psi8 / psi1 / psi6；沒有加權模型的 loss 用 psi8，只提供 prominent 分組）
      psi_value     baseline 預測算出的 Ψ（不看標註），同 results/analysis/test_BUSI_percase.csv
      prominent     psi_value 超過門檻（門檻 = 該 Ψ 訓練集加權清單的最小值，同 test_BUSI_selection.csv）
      low_dice      baseline Dice < 0.5
      baseline_dice H-SAM 官方 baseline（base）
      ctrl          對照組（權重全 1）
      loss          ctrl + 這個 loss
      weight        Ψ 加權專家（×3 ÷n），沒有 loss
      weight_loss   Ψ 加權 + 這個 loss（還沒訓練的留空）
      delta_loss    loss − ctrl（loss 的效果）
      delta_weight  weight_loss − loss（同一個 loss 下，加權的效果）
  summary_BUSI.csv：同一種 loss 下 Ψ 加權的效果，一列 = loss × Ψ × 組別（all = 130 張、prominent、low_dice = 低分 12 張）
      loss          none = 沒有加 loss（對照組 vs Ψ 專家）
      ctrl          對照組的平均 Dice（參考）
      loss_only     只加 loss（沒加權）的平均 Dice；loss = none 時就是 ctrl
      weight_loss   Ψ 加權 + 同一個 loss 的平均 Dice；loss = none 時就是 Ψ 專家
      delta_weight  weight_loss − loss_only = 加權的效果；p_weight = Wilcoxon 配對檢定
      n_up / n_down 加權後變好 / 變差的張數
  hard_cases_BUSI.csv：困難樣本 = baseline 或 ctrl 的 Dice < 0.5，每個模型的 Dice 與 < 0.5 的模型數
  low_dice_BUSI.csv：低分 12 張（baseline Dice < 0.5）在每個 loss × Ψ 的前後：ctrl → 只加 loss → 加權 + loss
      delta_total = weight_loss − ctrl（兩者都加的總改善）；rescued = ctrl < 0.5 且 weight_loss ≥ 0.5
  methods.txt：每種 loss 的做法、論文、連結、程式
用法（H-SAM 資料夾）：python loss_tables_hsam.py --out ../outputs --repo ~/桌面/論文/psi-weighted-hsam
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

LOSSES = {   # loss → 有加權版本的 Ψ
    'tc1': [8, 1, 6], 'el1': [8], 'star5h': [1], 'focal': [8], 'tversky': [8], 'boundary2': [8],
}
PSI = {1: 'psi1_convex', 6: 'psi6_cc', 8: 'psi8_rotation'}

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='../outputs')
ap.add_argument('--repo', default=os.path.expanduser('~/桌面/論文/psi-weighted-hsam'))
args = ap.parse_args()
D = os.path.join(args.repo, 'results', 'losses')
os.makedirs(D, exist_ok=True)


def rd(m):
    f = os.path.join(args.out, f'busi_HSAM_{m}', 'percase_last.csv')
    if not os.path.exists(f):
        return None
    t = pd.read_csv(f, encoding='utf-8-sig').set_index('case')
    return t.loc[t.split == 'test', 'dice']


def p(a, b):
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    return wilcoxon(a, b).pvalue if len(a) and (np.abs(a - b) > 1e-12).any() else np.nan


T = pd.read_csv(os.path.join(args.repo, 'results', 'analysis', 'test_BUSI_percase.csv'), encoding='utf-8-sig')
base, ctrl = rd('base'), rd('ctrl')
te = ctrl.index
SEL = {j: T[T.expert == f'busi_HSAM_psi{j}w3n'].set_index('case').reindex(te) for j in PSI}
for j, s in SEL.items():
    assert s.prominent.notna().all(), f'test_BUSI_percase.csv 缺 Ψ{j} 的測試影像'   # psi_value 可為空（預測沒有腫瘤時 Ψ1 無法計算）
    assert np.allclose(s.baseline_dice, base.reindex(te), atol=1e-3), 'baseline Dice 對不上'
    assert np.allclose(s.before_control, ctrl.reindex(te), atol=1e-3), 'ctrl Dice 對不上'

na = lambda x: x.reindex(te) if x is not None else pd.Series(np.nan, index=te)


def summarize(L, j, d, before, after):   # 加權前 before → 加權後 after，三個組別
    out = []
    for g, mk in (('all', np.ones(len(d), bool)), ('prominent', d.prominent == 'yes'), ('low_dice', d.low_dice == 'yes')):
        x = d[mk]
        dw = x[after] - x[before]
        out.append(dict(loss=L, psi=f'psi{j}', group=g, n=len(x), ctrl=x.ctrl.mean(), loss_only=x[before].mean(),
                        weight_loss=x[after].mean(), delta_weight=dw.mean(), p_weight=p(x[after], x[before]),
                        n_up=int((dw > 1e-12).sum()), n_down=int((dw < -1e-12).sum())))
    return out
ALL, SUM, MODELS = [], [], {'baseline': base, 'ctrl': ctrl}
for L, js in LOSSES.items():
    lo = rd(f'ctrl_{L}')
    if lo is None:
        print(f'略過 {L}：沒有 ctrl_{L}')
        continue
    MODELS[f'ctrl_{L}'] = lo
    rows = []
    for j in js:
        s = SEL[j]
        w, wl = rd(f'psi{j}w3n'), rd(f'psi{j}w3n_{L}')
        MODELS[f'psi{j}w3n'] = w
        if wl is not None:
            MODELS[f'psi{j}w3n_{L}'] = wl
        d = pd.DataFrame(dict(psi=f'psi{j}', case=te, psi_value=s.psi_value.values, prominent=s.prominent.values,
                              low_dice=s.low_dice.values, baseline_dice=base.reindex(te).values, ctrl=ctrl.reindex(te).values,
                              loss=na(lo).values, weight=na(w).values, weight_loss=na(wl).values))
        d['delta_loss'] = d['loss'] - d['ctrl']
        d['delta_weight'] = d['weight_loss'] - d['loss']
        rows.append(d)
        if wl is not None:
            SUM += summarize(L, j, d, 'loss', 'weight_loss')
    P = pd.concat(rows, ignore_index=True)
    P.to_csv(os.path.join(D, f'{L}_BUSI_percase.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
    ALL.append(P[P.low_dice == 'yes'].assign(loss_name=L))
    print(f'{L}：{len(P)} 列（Ψ {js}）')

for j in (8, 1, 6):   # 沒有 loss：對照組 → Ψ 專家
    s_, w = SEL[j], rd(f'psi{j}w3n')
    d = pd.DataFrame(dict(prominent=s_.prominent.values, low_dice=s_.low_dice.values, ctrl=ctrl.reindex(te).values, weight=w.reindex(te).values))
    SUM += summarize('none', j, d, 'ctrl', 'weight')
S = pd.DataFrame(SUM)
S.to_csv(os.path.join(D, 'summary_BUSI.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')

# 低分 12 張的前後（每個 loss × Ψ）
LD = pd.concat(ALL, ignore_index=True)
LD['delta_total'] = LD['weight_loss'] - LD['ctrl']
LD['rescued'] = np.where(LD.weight_loss.isna(), '', np.where((LD.ctrl < 0.5) & (LD.weight_loss >= 0.5), 'yes', 'no'))
LD = LD[['loss_name', 'psi', 'case', 'prominent', 'baseline_dice', 'ctrl', 'loss', 'weight', 'weight_loss',
         'delta_loss', 'delta_weight', 'delta_total', 'rescued']].rename(columns={'loss_name': 'loss_type', 'loss': 'loss_only'})
LD = LD.sort_values(['loss_type', 'psi', 'baseline_dice'], kind='stable')
LD.to_csv(os.path.join(D, 'low_dice_BUSI.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')

# 困難樣本：baseline 或 ctrl < 0.5
M = pd.DataFrame({k: v.reindex(te) for k, v in MODELS.items() if v is not None})
hard = M.index[(M['baseline'] < 0.5) | (M['ctrl'] < 0.5)]
H = M.loc[hard].copy()
H.insert(0, 'psi8_prominent', SEL[8].prominent.reindex(hard).values)
H.insert(1, 'psi1_prominent', SEL[1].prominent.reindex(hard).values)
H['n_models'] = M.shape[1]
H['n_below_05'] = (M.loc[hard] < 0.5).sum(axis=1)
H = H.sort_values(['n_below_05', 'baseline']).rename_axis('case').reset_index()
H.to_csv(os.path.join(D, 'hard_cases_BUSI.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')

# 方法說明
open(os.path.join(D, 'methods.txt'), 'w', encoding='utf-8').write(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'loss_methods.txt'), encoding='utf-8').read())

pd.set_option('display.width', 250)
print(S.round(4).to_string(index=False))
print(f'困難樣本 {len(H)} 張；→ {D}')
