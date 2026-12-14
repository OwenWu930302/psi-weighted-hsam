#!/bin/bash
# 其他 Ψ 加權 + 特徵 loss（H-SAM，BUSI）：把目前最好的旋轉一致性（tc1）加到 Ψ1、Ψ6 專家上
#   busi_HSAM_psi1w3n_tc1 = psi1w3n + 旋轉一致性（--feat_mode tc，λ 1，±15°，與 psi8w3n_tc1 完全相同的設定）
#   busi_HSAM_psi6w3n_tc1 = psi6w3n + 旋轉一致性
#   MODE=elastic 時改成彈性變形（_el1，與 psi8w3n_el1 相同的設定）
#   其餘設定與 run_hsam_busi.sh 完全相同（250 epoch、batch 16、同一個亂數種子）；--accum 4（兩個分支同時保留計算圖）
#   ctrl_tc1、ctrl_el1 已經有了，不重跑
# 每個模型約 5.5 小時，共約 11 小時；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_feat_other.sh > run_hsam_feat_other.log 2>&1 &
#   彈性變形版：MODE=elastic nohup bash run_hsam_feat_other.sh > run_hsam_feat_other_el.log 2>&1 &
# 進度：grep -a "=====\|✗\|測試 Dice" run_hsam_feat_other.log | tail -n 3
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
DATA=${DATA:-$BASE/data/busi}
OUT=${OUT:-$BASE/outputs}
PSI=${PSI:-$BASE/psi_lists}
SAMCK=${SAMCK:-checkpoints/sam_vit_b_01ec64.pth}
PSI_LIB=${PSI_LIB:-$HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py}
MODE=${MODE:-tc}
case $MODE in tc) R=tc1 ;; elastic) R=el1 ;; *) echo "✗ MODE 只能是 tc 或 elastic"; exit 1 ;; esac
EPOCHS=250
LAST=$((EPOCHS - 1))
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
wlist() {   # 找 Ψj 的加權清單（psi_lists/wcases_busi_psij_*.csv，必須剛好一個）
  local f=( "$PSI"/wcases_busi_psi$1_*.csv )
  [ ${#f[@]} -eq 1 ] && [ -f "${f[0]}" ] || { echo "✗ psi_lists 裡 Ψ$1 的加權清單不是剛好一個：${f[*]}" >&2; exit 1; }
  echo "${f[0]}"
}
W1=$(wlist 1) || exit 1
W6=$(wlist 6) || exit 1
for f in train.py trainer.py predict_hsam.py compare_feat_hsam.py "$SAMCK" "$PSI_LIB" "$DATA/lists/train.txt" \
         "$OUT/busi_HSAM_ctrl/percase_last.csv" "$OUT/busi_HSAM_ctrl_$R/percase_last.csv" \
         "$OUT/busi_HSAM_psi1w3n/percase_last.csv" "$OUT/busi_HSAM_psi6w3n/percase_last.csv" "$OUT/busi_HSAM_base/percase_last.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "特徵loss-elastic" trainer.py || { echo "✗ trainer.py 尚未加入特徵 loss（patch_hsam_feat*.py）"; exit 1; }
echo "Ψ1 清單：$W1"; echo "Ψ6 清單：$W6"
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

for j in 1 6; do
  W=$W1; [ $j = 6 ] && W=$W6
  train busi_HSAM_psi${j}w3n_$R --wcases "$W" --wfactor 3 --feat_rot 1 --feat_mode $MODE
  predict busi_HSAM_psi${j}w3n_$R; check busi_HSAM_psi${j}w3n_$R
  step "2 × 2 比較：Ψ$j 加權 × $R"
  python compare_feat_hsam.py --out "$OUT" --tag $R --expert psi${j}w3n 2>/dev/null || exit 1
done
step "全部完成"
