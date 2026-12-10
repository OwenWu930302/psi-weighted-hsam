#!/bin/bash
# 特徵 loss 第 2、3 步（重跑版）（H-SAM，BUSI），各自做 2 × 2（已有的 ctrl、專家 × 加特徵 loss 的兩個新模型）
#   第 3 步：Mirikharaji & Hamarneh, MICCAI 2018 的星形先驗（--star 5，對應 Ψ1 凸性）
#     上一版從 epoch 0 就加，busi_HSAM_ctrl_star5 崩壞（整張不預測腫瘤，Dice 0），舊資料夾保留不用
#     這版照論文「先監督訓練、再加星形先驗微調」：前 125 epoch 只用監督 loss，後 125 epoch 才加（--star_start 125）
#     busi_HSAM_ctrl_star5h    = ctrl    + 星形先驗（後半）   （--accum 2，與 ctrl、psi1w3n 相同）
#     busi_HSAM_psi1w3n_star5h = psi1w3n + 星形先驗（後半）
#   第 2 步：Bortsova et al., MICCAI 2019 原本的彈性變形（--feat_mode elastic，λ 1）
#     busi_HSAM_ctrl_el1       = ctrl    + 彈性變形一致性       （--accum 4，兩個分支同時保留計算圖）
#     busi_HSAM_psi8w3n_el1    = psi8w3n + 彈性變形一致性
#   其餘設定與 run_hsam_busi.sh 完全相同（250 epoch、batch 16、同一個亂數種子）
# 先在 H-SAM 資料夾執行 python patch_hsam_star_start.py（patch_hsam_feat_more.py 已做過）
# 每個模型預測完會印測試集平均 Dice，低於 0.1 會標 ✗（模型崩壞），但不中斷
# 星形先驗每個約 3.5 小時、彈性變形每個約 5.5 小時，共約 18 小時；可中斷重跑（已完成的略過）
# 用法（H-SAM 資料夾、hsam 環境）：nohup bash run_hsam_feat_fix.sh > run_hsam_feat_fix.log 2>&1 &
# 進度：grep -a "=====\|✗\|測試 Dice" run_hsam_feat_fix.log | tail -n 3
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
         "$PSI/wcases_busi_psi8_rotation.csv" "$PSI/wcases_busi_psi1_convex.csv" \
         "$OUT/busi_HSAM_ctrl/percase_last.csv" "$OUT/busi_HSAM_psi8w3n/percase_last.csv" "$OUT/busi_HSAM_psi1w3n/percase_last.csv" "$OUT/busi_HSAM_base/percase_last.csv"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
grep -q "特徵loss-elastic" trainer.py || { echo "✗ trainer.py 尚未加入 --feat_mode elastic、--star，請先執行 python patch_hsam_feat_more.py"; exit 1; }
grep -q "star_start" trainer.py || { echo "✗ trainer.py 尚未加入 --star_start，請先執行 python patch_hsam_star_start.py"; exit 1; }
ckpt() { ls "$OUT/$1"/*/epoch_$LAST.pth 2>/dev/null | head -n 1; }

train() {   # train <名稱> <accum> [額外參數]（與 run_hsam_busi.sh 相同的指令）
  local n=$1 acc=$2; shift 2
  step "訓練 $n --accum $acc $*"
  if [ -n "$(ckpt $n)" ]; then echo "已完成，略過"; return 0; fi
  rm -rf "$OUT/$n"
  python train.py --root_path "$DATA/train_npz" --output "$OUT/$n" --split train --batch_size 8 --base_lr 0.0026 \
    --img_size 512 --warmup --dice_param 0.9 --AdamW --max_epochs $EPOCHS --stop_epoch $EPOCHS --num_classes 1 \
    --dataset Synapse --list_dir "$DATA/lists" --ckpt "$SAMCK" --accum $acc "$@" > "$OUT/${n}_train.log" 2>&1 || { echo "✗ 訓練失敗，見 $OUT/${n}_train.log"; tail -n 5 "$OUT/${n}_train.log"; exit 1; }
  grep -a "iteration" "$OUT/${n}_train.log" | tail -n 1
  grep -a "特徵loss.*\] epoch" "$OUT/${n}_train.log" | sed -n '1p;$p'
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

# 第 3 步（星形先驗）先跑：時間較短
train busi_HSAM_ctrl_star5h 2 --per_case_loss --star 5 --star_start 125
predict busi_HSAM_ctrl_star5h; check busi_HSAM_ctrl_star5h
train busi_HSAM_psi1w3n_star5h 2 --wcases "$PSI/wcases_busi_psi1_convex.csv" --wfactor 3 --star 5 --star_start 125
predict busi_HSAM_psi1w3n_star5h; check busi_HSAM_psi1w3n_star5h
step "2 × 2 比較：星形先驗（Ψ1）"
python compare_feat_hsam.py --out "$OUT" --tag star5h --expert psi1w3n 2>/dev/null || exit 1

# 第 2 步（Bortsova 彈性變形）
train busi_HSAM_ctrl_el1 4 --per_case_loss --feat_rot 1 --feat_mode elastic
predict busi_HSAM_ctrl_el1; check busi_HSAM_ctrl_el1
train busi_HSAM_psi8w3n_el1 4 --wcases "$PSI/wcases_busi_psi8_rotation.csv" --wfactor 3 --feat_rot 1 --feat_mode elastic
predict busi_HSAM_psi8w3n_el1; check busi_HSAM_psi8w3n_el1
step "2 × 2 比較：彈性變形（Ψ8）"
python compare_feat_hsam.py --out "$OUT" --tag el1 --expert psi8w3n 2>/dev/null || exit 1
step "全部完成"
