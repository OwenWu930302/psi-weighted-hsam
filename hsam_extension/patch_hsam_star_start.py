"""
星形先驗加上 --star_start（patch_hsam_feat_more.py 之後執行）
  原因：從頭就加星形先驗，模型會走到「整張都不預測腫瘤」的捷徑（預測處處相同時 L_sh = 0），busi_HSAM_ctrl_star5 測試 Dice = 0
  論文（Mirikharaji & Hamarneh 2018）是先只用 CE 訓練，再加星形先驗微調；這裡在同一個 250 epoch 內做：
    epoch < --star_start 只用原本的監督 loss（= 對照組），之後才加 β·L_sh；總 epoch、學習率排程都不變
  --star_start 預設 0（與修改前完全相同）
  另外每個 epoch 記錄預測前景比例（第二個 decoder，argmax），模型若崩壞會變成 0
修改處標 [特徵loss-star]
用法（在 H-SAM 資料夾）：python patch_hsam_star_start.py
"""
import sys

TAG = 'star_start'
TRAIN = [(
    "parser.add_argument('--star', type=float, default=0.0, help='星形先驗 loss 的權重 β（Mirikharaji 2018；0 = 不加）')   # [特徵loss-star]\n",
    "parser.add_argument('--star', type=float, default=0.0, help='星形先驗 loss 的權重 β（Mirikharaji 2018；0 = 不加）')   # [特徵loss-star]\n"
    "parser.add_argument('--star_start', type=int, default=0, help='從第幾個 epoch 開始加星形先驗（之前只用監督 loss）')   # [特徵loss-star]\n",
)]
TRAINER = [
    ("        logging.info(f'[特徵loss-star] 星形先驗 β = {args.star}（m = 6、d = 8）')\n",
     "        logging.info(f'[特徵loss-star] 星形先驗 β = {args.star}（m = 6、d = 8），從 epoch {args.star_start} 開始')\n"),
    ("        star_sum, star_n = 0.0, 0   # [特徵loss-star]\n",
     "        star_sum, star_n = 0.0, 0   # [特徵loss-star]\n"
     "        fg_sum = 0.0   # [特徵loss-star] 預測前景比例\n"),
    ("                    if args.star > 0:   # [特徵loss-star] 監督 loss 加上 β·L_sh（兩個 decoder 同比重，÷ n）\n"
     "                        ls = ",
     "                    if args.star > 0:   # [特徵loss-star] 預測前景比例（看模型有沒有崩壞）\n"
     "                        fg_sum = fg_sum + float((o2['low_res_logits'].detach().argmax(1) > 0).float().mean()) * len(idx)\n"
     "                    if args.star > 0 and epoch_num >= args.star_start:   # [特徵loss-star] 監督 loss 加上 β·L_sh（兩個 decoder 同比重，÷ n）\n"
     "                        ls = "),
    ("                        star_sum, star_n = star_sum + float(ls) * len(idx), star_n + len(idx)\n",
     "                        star_sum = star_sum + float(ls) * len(idx)\n"
     "                    if args.star > 0:   # [特徵loss-star]\n"
     "                        star_n = star_n + len(idx)\n"),
    ("            logging.info(f'[特徵loss-star] epoch {epoch_num} 星形先驗平均 {star_sum / max(star_n, 1):.4f}')\n",
     "            logging.info(f'[特徵loss-star] epoch {epoch_num} 星形先驗平均 {star_sum / max(star_n, 1):.4f}，預測前景比例 {fg_sum / max(star_n, 1):.4f}')\n"),
]


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[特徵loss-star]' not in s:
        sys.exit(f'✗ {fn}：請先執行 python patch_hsam_feat_more.py')
    for a, b in pairs:
        if s.count(a) != 1:
            sys.exit(f'✗ {fn}：找不到要修改的位置（兩個檔案都沒有改動）\n{a}')
        s = s.replace(a, b)
    return s


new = {fn: prepare(fn, p) for fn, p in (('train.py', TRAIN), ('trainer.py', TRAINER))}
for fn, txt in new.items():
    if txt is None:
        print(f'{fn}：已修改過，略過')
    else:
        open(fn, 'w', encoding='utf-8').write(txt)
        print(f'{fn}：已加入 --star_start')
