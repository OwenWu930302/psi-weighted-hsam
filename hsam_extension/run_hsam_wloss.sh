#!/bin/bash
# Ψ8 加權 + loss（H-SAM，BUSI）：看「門檻挑出來的影像（prominent）在加權後有沒有變好」，以及加權和 loss 能不能疊加
#   busi_HSAM_psi8w3n_jepaours   = psi8w3n + JEPA 特徵 loss（老師 = ~/桌面/JEPA/runs/full/jepa.pt，與 ctrl_jepaours 相同設定，--accum 4）
#   busi_HSAM_psi8w3n_tversky    = psi8w3n + Tversky（與 ctrl_tversky 相同設定，--accum 2）
#   busi_HSAM_psi8w3n_boundary2  = psi8w3n + Boundary 修正版（與 ctrl_boundary2 相同設定，--accum 2）
#   加權清單、×3、÷n 與 psi8w3n 完全相同；其餘設定與 ctrl 完全相同（250 epoch、batch 16、同一個亂數種子）
#   每個跑完自動預測（含 Ψ）並做 2 × 2 比較：ctrl / psi8w3n / ctrl_<loss> / psi8w3n_<loss>
# 約 13–15 小時；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_wloss.sh > run_hsam_wloss.log 2>&1 &
# 進度：grep -a "=====\|✗\|測試 Dice" run_hsam_wloss.log | tail -n 3
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
PSI=${PSI:-$BASE/psi_lists}
W8=$PSI/wcases_busi_psi8_rotation.csv
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
JCODE=${JCODE:-$HOME/桌面/JEPA}
JPT=${JPT:-$JCODE/runs/full/jepa.pt}
EPOCHS=250
LAST=$((EPOCHS - 1))
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" "$W8" "$JPT" \
         "$OUT/busi_HSAM_ctrl/percase_last.csv" "$OUT/busi_HSAM_psi8w3n/percase_last.csv" \
         "$OUT/busi_HSAM_ctrl_jepaours/percase_last.csv" "$OUT/busi_HSAM_ctrl_tversky/percase_last.csv" "$OUT/busi_HSAM_ctrl_boundary2/percase_last.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "特徵loss-jepa" trainer.py && grep -q "bd_schedule" trainer.py || { echo "✗ trainer.py 缺少 JEPA 或 boundary2 的 patch"; exit 1; }
pgrep -f "python train.py|jepa_expert_pipeline.py|diag_npz_hsam.py" > /dev/null && { echo "✗ GPU 上還有別的工作，請等它跑完"; exit 1; }
echo "Ψ8 清單：$W8"
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

run() {   # run <loss 名稱> <accum> [額外參數]
  local L=$1 A=$2; shift 2
  local n=busi_HSAM_psi8w3n_$L
  step "訓練 $n --wcases Ψ8 --wfactor 3 --accum $A $*"
  if [ -z "$(ckpt $n)" ]; then
    rm -rf "$OUT/$n"
    python train.py --root_path "$DATA/train_npz" --output "$OUT/$n" --split train --batch_size 8 --base_lr 0.0026 \
      --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
      --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum $A \
      --wcases "$W8" --wfactor 3 "$@" > "$OUT/${n}_train.log" 2>&1 \
      || { echo "✗ 訓練失敗，見 $OUT/${n}_train.log"; tail -n 5 "$OUT/${n}_train.log"; return 1; }
    grep -a "iteration" "$OUT/${n}_train.log" | tail -n 1
  else
    echo "已完成，略過"
  fi
  step "預測 $n（訓練集 + 測試集，epoch $LAST）"
  [ -f "$OUT/$n/percase_last.csv" ] || python predict_hsam.py --lora_ckpt "$(ckpt $n)" --data "$DATA" --out "$OUT/$n" --ckpt "$SAMCK" \
    --device cuda --psi_lib "$PSI_LIB" --psi || { echo "✗ 預測失敗"; return 1; }
  python -c "import pandas as pd; d=pd.read_csv('$OUT/$n/percase_last.csv'); d=d[d.split=='test']; m=d.dice.mean(); print(('✗ 模型崩壞？' if m < 0.1 else '') + f'$n 測試 Dice {m:.4f}，預測前景像素平均 {d.pred_pixels.mean():.0f}')"
  step "2 × 2 比較：Ψ8 加權 × $L"
  python -W ignore compare_feat_hsam.py --out "$OUT" --tag $L --expert psi8w3n
}

run jepaours 4 --jepa_loss 1 --jepa_teacher "$JPT" --jepa_code "$JCODE"
run tversky 2 --seg_loss tversky
run boundary2 2 --seg_loss boundary --bd_schedule increase --bd_norm
step "全部完成"
