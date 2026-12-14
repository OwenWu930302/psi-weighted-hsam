#!/bin/bash
# Boundary loss 修正版（H-SAM，BUSI）：busi_HSAM_ctrl_boundary2 = ctrl + boundary（--bd_schedule increase --bd_norm）
#   其餘設定與 ctrl 完全相同（250 epoch、batch 16、--accum 2、同一個亂數種子）；約 4 小時
#   上一版 busi_HSAM_ctrl_boundary 崩壞（Dice 0），資料夾保留不用
# 先在 H-SAM 資料夾執行 python patch_hsam_boundary2.py
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_boundary2.sh > run_hsam_boundary2.log 2>&1 &
# 中途檢查（約 30 分鐘後，loss_dice2 要明顯低於 0.5）：
#   grep -a "boundary α\|iteration" ../outputs/busi_HSAM_ctrl_boundary2_train.log | awk '/α/{a=$0; getline; if (++k%10==1) print a" | "$0}'
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
EPOCHS=250
LAST=$((EPOCHS - 1))
N=busi_HSAM_ctrl_boundary2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" "$OUT/busi_HSAM_ctrl/percase_last.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "bd_schedule" trainer.py || { echo "✗ 請先執行 python patch_hsam_boundary2.py"; exit 1; }
pgrep -f "python train.py|jepa_expert_pipeline.py|diag_npz_hsam.py" > /dev/null && { echo "✗ GPU 上還有別的工作（H-SAM 訓練、JEPA 或診斷），請等它跑完"; exit 1; }
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

step "訓練 $N --per_case_loss --seg_loss boundary --bd_schedule increase --bd_norm"
if [ -z "$(ckpt $N)" ]; then
  rm -rf "$OUT/$N"
  python train.py --root_path "$DATA/train_npz" --output "$OUT/$N" --split train --batch_size 8 --base_lr 0.0026 \
    --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
    --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum 2 \
    --per_case_loss --seg_loss boundary --bd_schedule increase --bd_norm > "$OUT/${N}_train.log" 2>&1 \
    || { echo "✗ 訓練失敗，見 $OUT/${N}_train.log"; tail -n 5 "$OUT/${N}_train.log"; exit 1; }
  grep -a "iteration" "$OUT/${N}_train.log" | tail -n 1
else
  echo "已完成，略過"
fi

step "預測 $N（訓練集 + 測試集，epoch $LAST）"
[ -f "$OUT/$N/percase_last.csv" ] || python predict_hsam.py --lora_ckpt "$(ckpt $N)" --data "$DATA" --out "$OUT/$N" --ckpt "$SAMCK" \
  --device cuda --psi_lib "$PSI_LIB" --psi || { echo "✗ 預測失敗"; exit 1; }
python -c "import pandas as pd; d=pd.read_csv('$OUT/$N/percase_last.csv'); d=d[d.split=='test']; m=d.dice.mean(); print(('✗ 模型崩壞？' if m < 0.1 else '') + f'$N 測試 Dice {m:.4f}，預測前景像素平均 {d.pred_pixels.mean():.0f}')"

step "比較：focal tversky boundary2"
python compare_feat_hsam.py --out "$OUT" --tag focal tversky boundary2 --expert psi8w3n 2>/dev/null
step "全部完成"
