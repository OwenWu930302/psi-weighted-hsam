"""
Boundary loss 修正版（在 patch_hsam_loss.py 之後執行）
  上一版（rebalance、距離以 256 像素為單位）在 α ≈ 0.2–0.3（epoch 20–30）就崩壞：
    α·φ 的大小約 0.2 × 100 像素 = 20，遠大於原本的 loss（約 0.5），模型被推成「整張都是背景」
  新增兩個選項（不給時與修改前完全相同）：
    --bd_schedule increase  論文的另一種排程（Kervadec 2019 第 3.4 節）：原本的 loss 權重固定為 1，
                            L = 原本的 loss + α·L_B，α 從 0.01 起每個 epoch 加 0.01，到 1 為止（結束時兩者一樣重）
    --bd_norm               φ 除以每張影像的 max|φ|，縮到 [−1, 1]，讓 L_B 與原本的 loss 同一個大小（論文沒有，這裡加的）
修改處標 [loss替換]
用法（在 H-SAM 資料夾）：python patch_hsam_boundary2.py
"""
import sys

TAG = 'bd_schedule'
TRAIN = [(
    "                    help='分割 loss：cedice = 原本的 CE + Dice；focal / tversky / boundary 見 patch_hsam_loss.py')   # [loss替換]\n",
    "                    help='分割 loss：cedice = 原本的 CE + Dice；focal / tversky / boundary 見 patch_hsam_loss.py')   # [loss替換]\n"
    "parser.add_argument('--bd_schedule', default='rebalance', choices=['rebalance', 'increase'],\n"
    "                    help='boundary 的排程：rebalance =（1 − α）·原本 + α·L_B；increase = 原本 + α·L_B（α 最大 1）')   # [loss替換]\n"
    "parser.add_argument('--bd_norm', action='store_true', help='φ 除以每張的 max|φ|（縮到 [−1, 1]）')   # [loss替換]\n",
)]
TRAINER = [
    ("    return torch.from_numpy(out * (256.0 / lab.shape[-1])).to(label_batch.device)\n",
     "    if SEG.get('norm'):   # [loss替換] --bd_norm：每張除以 max|φ|\n"
     "        out = out / np.maximum(np.abs(out).reshape(len(out), -1).max(1), 1e-6)[:, None, None]\n"
     "        return torch.from_numpy(out.astype(np.float32)).to(label_batch.device)\n"
     "    return torch.from_numpy(out * (256.0 / lab.shape[-1])).to(label_batch.device)\n"),
    ("        loss_i = (1 - SEG['alpha']) * loss_i + SEG['alpha'] * lb\n",
     "        if SEG.get('sched') == 'increase':   # [loss替換] --bd_schedule increase：原本 + α·L_B\n"
     "            loss_i = loss_i + SEG['alpha'] * lb\n"
     "        else:\n"
     "            loss_i = (1 - SEG['alpha']) * loss_i + SEG['alpha'] * lb\n"),
    ("            SEG['alpha'] = min(0.99, 0.01 * (epoch_num + 1))\n",
     "            SEG['alpha'] = min(1.0 if args.bd_schedule == 'increase' else 0.99, 0.01 * (epoch_num + 1))\n"),
    ("    SEG['loss'] = args.seg_loss   # [loss替換]\n",
     "    SEG['loss'] = args.seg_loss   # [loss替換]\n"
     "    SEG['sched'], SEG['norm'] = args.bd_schedule, args.bd_norm   # [loss替換] boundary 修正版\n"
     "    if args.seg_loss == 'boundary':\n"
     "        logging.info(f'[loss替換] boundary 排程 {args.bd_schedule}，φ 正規化 {args.bd_norm}')\n"),
]


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[loss替換]' not in s:
        sys.exit(f'✗ {fn}：請先執行 python patch_hsam_loss.py')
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
        print(f'{fn}：已加入 --bd_schedule、--bd_norm')
