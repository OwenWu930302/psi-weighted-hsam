#!/bin/bash
# JEPA 特徵 loss（H-SAM，BUSI）：US-JEPA 的固定老師 + FS-JEPA 的訓練時 JEPA 分支，用教授 jepa_expert_pipeline.py 的元件
#   busi_HSAM_ctrl_jepaours = ctrl + λ·L_jepa，老師 = 教授流程第 1 步用 BUSI 訓練集訓練的 JEPA 編碼器（固定）
#   busi_HSAM_ctrl_jepaema  = ctrl + λ·L_jepa，老師 = H-SAM 編碼器的 EMA 複本（FS-JEPA 原本的做法，對照用）
#   λ = 1；其餘設定與 ctrl 完全相同（250 epoch、batch 16、同一個亂數種子）；--accum 4（多一次編碼器的計算圖）
#   推論時不用 JEPA 分支，預測程式不變
# 先在 H-SAM 資料夾執行 python patch_hsam_jepa.py（其他 patch 已做過）
# 每個約 6 小時（估計），共約 12 小時；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_jepa.sh > run_hsam_jepa.log 2>&1 &
# 進度：grep -a "=====\|✗\|測試 Dice" run_hsam_jepa.log | tail -n 3
#       grep -a "JEPA loss 平均" ../outputs/busi_HSAM_ctrl_jepaours_train.log | tail -n 3
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
EPOCHS=250
LAST=$((EPOCHS - 1))
JCODE=${JCODE:-$HOME/桌面/JEPA}
JPT=${JPT:-$JCODE/runs/full/jepa.pt}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" "$OUT/busi_HSAM_ctrl/percase_last.csv" "$JCODE/jepa_expert_pipeline.py" "$JCODE/jepa_pipeline_utils.py" "$JPT"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "特徵loss-jepa" trainer.py || { echo "✗ 請先執行 python patch_hsam_jepa.py"; exit 1; }
pgrep -f "python train.py|jepa_expert_pipeline.py|diag_npz_hsam.py" > /dev/null && { echo "✗ GPU 上還有別的工作（H-SAM 訓練、JEPA 或診斷），請等它跑完"; exit 1; }
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

check() {   # 測試集平均 Dice；< 0.1 視為崩壞
  python -c "import pandas as pd; d=pd.read_csv('$OUT/$1/percase_last.csv'); d=d[d.split=='test']; m=d.dice.mean(); print(('✗ 模型崩壞？' if m < 0.1 else '') + f'$1 測試 Dice {m:.4f}，預測前景像素平均 {d.pred_pixels.mean():.0f}')"
}

run() {   # run <名稱> <老師>
  local N=$1 T=$2
  step "訓練 $N --per_case_loss --jepa_loss 1 --jepa_teacher $T"
  if [ -z "$(ckpt $N)" ]; then
    rm -rf "$OUT/$N"
    python train.py --root_path "$DATA/train_npz" --output "$OUT/$N" --split train --batch_size 8 --base_lr 0.0026 \
      --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
      --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum 4 \
      --per_case_loss --jepa_loss 1 --jepa_teacher "$T" --jepa_code "$JCODE" > "$OUT/${N}_train.log" 2>&1 \
      || { echo "✗ 訓練失敗，見 $OUT/${N}_train.log"; tail -n 5 "$OUT/${N}_train.log"; return 1; }
    grep -a "iteration" "$OUT/${N}_train.log" | tail -n 1
    grep -a "JEPA loss 平均" "$OUT/${N}_train.log" | sed -n '1p;$p'
  else
    echo "已完成，略過"
  fi
  step "預測 $N（訓練集 + 測試集，epoch $LAST）"
  [ -f "$OUT/$N/percase_last.csv" ] || python predict_hsam.py --lora_ckpt "$(ckpt $N)" --data "$DATA" --out "$OUT/$N" --ckpt "$SAMCK" \
    --device cuda --psi_lib "$PSI_LIB" --psi || { echo "✗ 預測失敗"; return 1; }
  check $N
}

run busi_HSAM_ctrl_jepaours "$JPT"
run busi_HSAM_ctrl_jepaema ema

step "比較：jepaours jepaema（與 ctrl、旋轉一致性 tc1 一起看）"
python compare_feat_hsam.py --out "$OUT" --tag jepaours jepaema tc1 --expert psi8w3n 2>/dev/null
step "全部完成"
