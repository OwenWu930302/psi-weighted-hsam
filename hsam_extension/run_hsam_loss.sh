#!/bin/bash
# 分割 loss 比較（H-SAM，BUSI）：Focal、Tversky、Boundary（教授指定）
#   busi_HSAM_ctrl_focal    = ctrl，CE 換成 focal loss（Lin 2017，γ = 2）
#   busi_HSAM_ctrl_tversky  = ctrl，Dice 的腫瘤類換成 Tversky（Salehi 2017，α = 0.3、β = 0.7）
#   busi_HSAM_ctrl_boundary = ctrl，加上 boundary loss（Kervadec 2019，rebalance）
#   EXPERT=1 時再跑 psi8w3n_focal / _tversky / _boundary（Ψ8 專家 + 同樣的 loss）
#   其餘設定與 ctrl 完全相同（250 epoch、batch 16、--accum 2、同一個亂數種子）
# 先在 H-SAM 資料夾執行 python patch_hsam_loss.py
# 每個模型約 4 小時（ctrl 3 個共約 12 小時）；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_loss.sh > run_hsam_loss.log 2>&1 &
#   含 Ψ8 專家：EXPERT=1 nohup bash run_hsam_loss.sh > run_hsam_loss.log 2>&1 &
# 進度：grep -a "=====\|✗\|測試 Dice" run_hsam_loss.log | tail -n 3
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
PSI=${PSI:-$BASE/psi_lists}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
EPOCHS=250
LAST=$((EPOCHS - 1))
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" \
         "$OUT/busi_HSAM_ctrl/percase_last.csv" "$OUT/busi_HSAM_psi8w3n/percase_last.csv" "$OUT/busi_HSAM_base/percase_last.csv" \
         "$PSI/wcases_busi_psi8_rotation.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "loss替換" trainer.py || { echo "✗ trainer.py 尚未加入 --seg_loss，請先執行 python patch_hsam_loss.py"; exit 1; }
pgrep -f "python train.py" > /dev/null && { echo "✗ 還有別的訓練在跑（python train.py），請等它跑完再開始"; exit 1; }
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

train() {   # train <名稱> [額外參數]（與 run_hsam_busi.sh 相同的指令）
  local n=$1; shift
  step "訓練 $n $*"
  if [ -n "$(ckpt $n)" ]; then echo "已完成，略過"; return 0; fi
  rm -rf "$OUT/$n"
  python train.py --root_path "$DATA/train_npz" --output "$OUT/$n" --split train --batch_size 8 --base_lr 0.0026 \
    --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
    --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum 2 "$@" > "$OUT/${n}_train.log" 2>&1 || { echo "✗ 訓練失敗，見 $OUT/${n}_train.log"; tail -n 5 "$OUT/${n}_train.log"; exit 1; }
  grep -a "iteration" "$OUT/${n}_train.log" | tail -n 1
}

predict() {   # 訓練集 + 測試集，含 Ψ
  local n=$1
  step "預測 $n（訓練集 + 測試集，epoch $LAST）"
  if [ -f "$OUT/$n/percase_last.csv" ]; then echo "已完成，略過"; return 0; fi
  python predict_hsam.py --lora_ckpt "$(ckpt $n)" --data "$DATA" --out "$OUT/$n" --ckpt "$SAMCK" --device cuda \
    --psi_lib "$PSI_LIB" --psi || { echo "✗ 預測失敗"; exit 1; }
}

check() {   # 測試集平均 Dice；< 0.1 視為崩壞
  python -c "import pandas as pd; d=pd.read_csv('$OUT/$1/percase_last.csv'); d=d[d.split=='test']; m=d.dice.mean(); print(('✗ 模型崩壞？' if m < 0.1 else '') + f'$1 測試 Dice {m:.4f}，預測前景像素平均 {d.pred_pixels.mean():.0f}')"
}

TAGS=""
for L in focal tversky boundary; do
  train busi_HSAM_ctrl_$L --per_case_loss --seg_loss $L
  predict busi_HSAM_ctrl_$L; check busi_HSAM_ctrl_$L
  if [ "${EXPERT:-0}" = 1 ]; then
    train busi_HSAM_psi8w3n_$L --wcases "$PSI/wcases_busi_psi8_rotation.csv" --wfactor 3 --seg_loss $L
    predict busi_HSAM_psi8w3n_$L; check busi_HSAM_psi8w3n_$L
  fi
  TAGS="$TAGS $L"
  step "比較：$TAGS"
  python compare_feat_hsam.py --out "$OUT" --tag $TAGS --expert psi8w3n 2>/dev/null || exit 1
done
step "全部完成"
