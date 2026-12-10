#!/bin/bash
# 特徵 loss：Bortsova et al., MICCAI 2019 的 transformation consistency（--feat_mode tc）× Ψ 加權 的 2 × 2 比較（H-SAM，BUSI）
#                      不加特徵 loss（已有）     加特徵 loss（本腳本訓練）
#   對照組（權重 1）    busi_HSAM_ctrl            busi_HSAM_ctrl_tc1
#   Ψ8 專家（× 3）      busi_HSAM_psi8w3n         busi_HSAM_psi8w3n_tc1
#   _tc1 = 論文做法：兩分支都回傳梯度、1 − soft IoU（背景、腫瘤平均）、λ 1、不 ramp-up；轉換用旋轉 ±15°（與 Ψ8 相同）
#   兩個分支同時保留計算圖，所以用 --accum 4（每份 4 張，顯示卡用量與原本 --accum 2 相近；逐張 loss 的值不變）
#   其餘設定與 run_hsam_busi.sh 完全相同（250 epoch、batch 16）
# 先在 H-SAM 資料夾執行 python patch_hsam_feat.py、python patch_hsam_feat_tc.py
# 每個模型約 5.5 小時，共約 11 小時；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_feat_tc.sh > run_hsam_feat_tc.log 2>&1 &
# 進度：grep -a "=====\|✗" run_hsam_feat_tc.log | tail -n 3
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
PSI=${PSI:-$BASE/psi_lists}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
LAMBDA=${LAMBDA:-1}
EPOCHS=250
LAST=$((EPOCHS - 1))
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" "$PSI/wcases_busi_psi8_rotation.csv" \
         "$OUT/busi_HSAM_ctrl/percase_last.csv" "$OUT/busi_HSAM_psi8w3n/percase_last.csv" "$OUT/busi_HSAM_base/percase_last.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "特徵loss-tc" trainer.py || { echo "✗ trainer.py 尚未加入 --feat_mode tc，請先執行 python patch_hsam_feat.py、python patch_hsam_feat_tc.py"; exit 1; }
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

train() {   # train <名稱> [額外參數]（與 run_hsam_busi.sh 相同的指令）
  local n=$1; shift
  step "訓練 $n $*"
  if [ -n "$(ckpt $n)" ]; then echo "已完成，略過"; return 0; fi
  rm -rf "$OUT/$n"
  python train.py --root_path "$DATA/train_npz" --output "$OUT/$n" --split train --batch_size 8 --base_lr 0.0026 \
    --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
    --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum 4 "$@" > "$OUT/${n}_train.log" 2>&1 || { echo "✗ 訓練失敗，見 $OUT/${n}_train.log"; tail -n 5 "$OUT/${n}_train.log"; exit 1; }
  grep -a "iteration" "$OUT/${n}_train.log" | tail -n 1
  grep -a "特徵loss\] epoch" "$OUT/${n}_train.log" | sed -n '1p;$p'
}

predict() {   # 訓練集 + 測試集，含 Ψ（看加了旋轉一致性後測試集的 Ψ8 有沒有變小）
  local n=$1
  step "預測 $n（訓練集 + 測試集，epoch $LAST）"
  if [ -f "$OUT/$n/percase_last.csv" ]; then echo "已完成，略過"; return 0; fi
  python predict_hsam.py --lora_ckpt "$(ckpt $n)" --data "$DATA" --out "$OUT/$n" --ckpt "$SAMCK" --device cuda \
    --psi_lib "$PSI_LIB" --psi || { echo "✗ 預測失敗"; exit 1; }
}

R=tc${LAMBDA}
train busi_HSAM_ctrl_$R --per_case_loss --feat_rot $LAMBDA --feat_mode tc
predict busi_HSAM_ctrl_$R
train busi_HSAM_psi8w3n_$R --wcases "$PSI/wcases_busi_psi8_rotation.csv" --wfactor 3 --feat_rot $LAMBDA --feat_mode tc
predict busi_HSAM_psi8w3n_$R

step "2 × 2 比較（最後一個 epoch，測試集 130 張）"
python compare_feat_hsam.py --out "$OUT" --tag $R || exit 1
step "全部完成"
