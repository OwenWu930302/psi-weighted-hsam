#!/bin/bash
# 用教授的 failure_diagnostics.py 驗證特徵 loss 與分割 loss 的模型（H-SAM，BUSI 測試集 130 張，last）
#   每個模型：失敗（Dice < 0.5）幾張、失敗類型（delineation / wrong-choice / missed）、候選排名 recall@k，
#             以及「它自己的」Ψ1、Ψ6、Ψ8（由它自己的預測算出，不看標註）抓失敗的 AUROC
#   作法同 run_diag_hsam.sh 第 2 步，另加 --features --feat_from <模型>；Ψ 門檻同 run_diag_hsam.sh（取自 baseline 的加權清單）
#   對照組與三個 Ψ 專家也重跑一次（加上 Ψ 的 AUROC；失敗類型與原本相同）
#   梯度檢驗（failure_diagnostics 第 2 部分）：ctrl 與每個 ctrl_<loss> 都算 Ψ8 加權清單的梯度和「該模型自己的失敗影像」的梯度方向
#     （rho_G > 0、A > 0 = 加權這份清單的那一步會讓失敗影像的 loss 下降 → 預測加權在這個 loss 下有沒有用；隨機對照 = 其餘訓練影像）
#   壞掉的模型（ctrl_star5、ctrl_boundary）不做
#   舊模型的 percase_last.csv 沒有 Ψ 欄位（當初預測沒加 --psi）：用同一個 last 權重重新預測一次（加 --psi），
#   放在 outputs/diag/psi_<模型>/，不覆蓋原本的結果
# 結果：outputs/diag/<模型>_last/ → 複製到 psi-weighted-hsam 的 results/diagnostics/<模型>_last/，
#       彙整表 results/losses/diag_BUSI.csv；最後執行 loss_tables_hsam.py 產生 results/losses/ 的其他檔案
# 用法（H-SAM 資料夾、hsam 環境；GPU 上不要有別的訓練）：bash run_diag_feat_hsam.sh > run_diag_feat_hsam.log 2>&1
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
REPO=${REPO:-$HOME/桌面/論文/psi-weighted-hsam}
CODE=${CODE:-$HOME/桌面/論文/psi-discussion/busi/code}
MLIST=${MLIST:-$HOME/桌面/論文/psi-weighted-ukan/weight_lists/moved_busi_dice02.csv}
PSI=$BASE/psi_lists
OUT=$BASE/outputs/diag
DATA=${DATA:-$BASE/data/busi}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
FD=$CODE/failure_diagnostics.py
NC=$CODE/name_cases.py
MODELS=${MODELS:-"ctrl psi1w3n psi6w3n psi8w3n ctrl_tc1 psi1w3n_tc1 psi6w3n_tc1 psi8w3n_tc1 ctrl_el1 psi8w3n_el1 ctrl_star5h psi1w3n_star5h ctrl_focal ctrl_tversky ctrl_boundary2 psi8w3n_tversky psi8w3n_boundary2 ctrl_jepaours ctrl_jepaema psi8w3n_jepaours"}
for f in diag_npz_hsam.py loss_tables_hsam.py loss_methods.txt predict_hsam.py $SAMCK $PSI_LIB $FD $NC $MLIST $PSI/wcases_busi_psi1_convex.csv $PSI/wcases_busi_psi8_rotation.csv; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "endswith('.csv')" diag_npz_hsam.py || { echo "✗ diag_npz_hsam.py 是舊版"; exit 1; }
for m in $MODELS; do
  [ -f "$BASE/outputs/busi_HSAM_$m/percase_last.csv" ] || { echo "✗ 找不到 busi_HSAM_$m/percase_last.csv"; exit 1; }
done
pgrep -f "python train.py|jepa_expert_pipeline.py" > /dev/null && { echo "✗ 還有訓練在跑（python train.py），請等它跑完"; exit 1; }
step() { echo; echo "===== $1　$(date '+%m/%d %H:%M')"; }
tau() { python -c "import pandas as pd; print(repr(float(pd.read_csv('$PSI/wcases_busi_$1.csv', encoding='utf-8-sig')['$1'].min()) - 1e-7))"; }
TAUS="--tau psi1_convex=$(tau psi1_convex) --tau psi6_cc=0 --tau psi8_rotation=$(tau psi8_rotation)"
echo "Ψ 門檻：$TAUS"
mkdir -p $OUT

step "0. failure_diagnostics.py 自我測試"
python $FD --selftest | tail -n 1 | grep -q PASSED || { echo "自我測試失敗"; exit 1; }
echo "PASSED"

haspsi() { python -c "import pandas as pd, sys; c = pd.read_csv('$1', nrows=1).columns; sys.exit(0 if {'psi1_convex', 'psi6_cc', 'psi8_rotation'} <= set(c) else 1)"; }
for m in $MODELS; do
  step "$m"
  P=$BASE/outputs/busi_HSAM_$m/percase_last.csv
  if ! haspsi "$P"; then
    P=$OUT/psi_$m/percase_last.csv
    if [ ! -f "$P" ]; then
      CK=$(ls "$BASE/outputs/busi_HSAM_$m"/*/epoch_249.pth 2>/dev/null | head -n 1)
      [ -n "$CK" ] || { echo "✗ 找不到 busi_HSAM_$m 的 epoch_249.pth"; exit 1; }
      echo "沒有 Ψ 欄位：用 $CK 重新預測（--psi）→ $OUT/psi_$m"
      python predict_hsam.py --lora_ckpt "$CK" --data "$DATA" --out "$OUT/psi_$m" --ckpt "$SAMCK" --device cuda \
        --psi_lib "$PSI_LIB" --psi > "$OUT/psi_$m.log" 2>&1 || { echo "✗ 預測失敗，見 $OUT/psi_$m.log"; exit 1; }
    fi
    python -c "import pandas as pd; a=pd.read_csv('$BASE/outputs/busi_HSAM_$m/percase_last.csv').set_index('case').dice; b=pd.read_csv('$P').set_index('case').dice.reindex(a.index); print(f'重新預測與原本的 Dice 最大差 {(a-b).abs().max():.6f}')"
  fi
  G=""; case $m in ctrl|ctrl_*) G="--grads --flag_list $PSI/wcases_busi_psi8_rotation.csv" ;; esac   # 梯度檢驗只做沒有加權的模型
  python diag_npz_hsam.py --model $m --base "$BASE" --features --feat_from "$P" $G || exit 1
  python $FD --npz $OUT/busi_HSAM_${m}_last.npz --out-dir $OUT/${m}_last --delta 0.5 $TAUS \
    --shape-features psi1_convex psi6_cc > $OUT/${m}_last.txt || exit 1
  python $NC $OUT/busi_HSAM_${m}_last.npz $OUT/${m}_last/per_case.csv $MLIST || exit 1
  mkdir -p $REPO/results/diagnostics/${m}_last
  cp $OUT/${m}_last/per_case.csv $OUT/${m}_last/summary.json $REPO/results/diagnostics/${m}_last/
done

step "彙整"
mkdir -p $REPO/results/losses
for f in diag_npz_hsam.py run_diag_feat_hsam.sh loss_tables_hsam.py loss_methods.txt losses_hsam.py patch_hsam_jepa.py run_hsam_jepa.sh run_hsam_wloss.sh; do
  [ -f "$f" ] && cp "$f" $REPO/hsam_extension/
done
python - "$OUT" "$REPO/results/losses/diag_BUSI.csv" $MODELS <<'PY'
import json, os, sys
import pandas as pd
out, csv, models = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for m in models:
    s = json.load(open(os.path.join(out, f'{m}_last', 'summary.json')))
    t, F = s['failure_types'], s.get('features', {})
    r = dict(model=f'busi_HSAM_{m}', n_failures=s['n_failures'], delineation=t.get('delineation', 0),
             wrong_choice=t.get('wrong-choice', 0), missed=t.get('missed', 0),
             recall_at_1=s['recall_at_k_on_failures']['1'])
    for k, lab in (('psi8_rotation', 'psi8'), ('psi1_convex', 'psi1'), ('psi6_cc', 'psi6')):
        e = F.get(k, {})
        r[f'{lab}_auroc'] = e.get('auroc')
        if lab == 'psi8':
            r['psi8_auroc_lo'], r['psi8_auroc_hi'] = (e.get('auroc_ci95') or [None, None])
    a, c = s.get('alignment_on_failures', {}), s.get('control_alignment_on_failures', {})   # 梯度檢驗（只有沒加權的模型）
    r['grad_rho_G'], r['grad_rho_G_random'] = a.get('rho_G'), c.get('rho_G')
    r['grad_frac_A_positive'] = s.get('frac_failures_with_A_positive')
    rows.append(r)
S = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(S.round(3).to_string(index=False))
S.to_csv(csv, index=False, encoding='utf-8-sig', float_format='%.4f')
print(f'→ {csv}')
PY
step "results/losses/ 逐張表、彙整、困難樣本、方法說明"
python -W ignore loss_tables_hsam.py --out "$BASE/outputs" --repo "$REPO" || exit 1
(cd $REPO && git status --short | head -n 40)
step "全部完成"
