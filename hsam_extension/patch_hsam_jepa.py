"""
JEPA 特徵 loss（H-SAM，BUSI）：結合兩篇論文與教授的 JEPA 程式（在其他 patch_hsam_*.py 之後執行）
  US-JEPA（Radhachandran et al., 2026，arXiv 2602.19322）：用 JEPA 預訓練一個編碼器，當成「固定不動的老師」
  FS-JEPA（Liu et al., 2026，arXiv 2608.12050）：分割網路訓練時多一個 JEPA 分支（遮住一部分、猜被遮住區塊），
                                                  它的誤差加進分割 loss，推論時拿掉；原文用 U-KAN 類網路、猜 KAN 的邊函數，
                                                  這裡換成 H-SAM、猜特徵（H-SAM 沒有 KAN）
  教授的 jepa_expert_pipeline.py：直接 import 它的 Cfg、JEPA、Predictor 與 jepa_pipeline_utils.sample_block_masks，不修改

  每次更新（每份）：
    1. sample_block_masks 在 16×16 的格子上選 4 個目標區塊與 1 個情境區塊（I-JEPA 的遮法，與教授程式相同）
    2. H-SAM 的影像編碼器（含 LoRA）只看情境區塊：其他區塊在正規化後設為 0；輸出 32×32 的特徵平均成 16×16
    3. Predictor（教授程式）從情境區塊的特徵，猜每個目標區塊的特徵，再線性投影到老師的維度
    4. 老師看完整影像給目標特徵（layer norm 後），SmoothL1 取 4 個目標區塊的平均 = L_jepa
    5. 總 loss = 原本的 loss + λ·L_jepa，一起 backward；預測器加進 optimizer，學習率排程與 LoRA 相同
  --jepa_teacher <jepa.pt>：老師 = 教授流程第 1 步用 BUSI 訓練集（517 張，不含測試集）訓練的 JEPA 目標編碼器（固定；US-JEPA 的做法）
  --jepa_teacher ema      ：老師 = H-SAM 影像編碼器的 EMA 複本，動量 0.996 線性增加到 1（FS-JEPA 原本的做法、教授程式的排程）
  推論時不用 JEPA 分支：存的權重、預測程式都不變；--jepa_loss 0（預設）時與修改前完全相同
  需要 --accum ≥ 2（多一次編碼器的計算圖）
修改處標 [特徵loss-jepa]
用法（在 H-SAM 資料夾）：python patch_hsam_jepa.py
"""
import sys

TAG = '[特徵loss-jepa]'
TRAIN = [(
    "parser.add_argument('--bd_norm', action='store_true', help='φ 除以每張的 max|φ|（縮到 [−1, 1]）')   # [loss替換]\n",
    "parser.add_argument('--bd_norm', action='store_true', help='φ 除以每張的 max|φ|（縮到 [−1, 1]）')   # [loss替換]\n"
    "parser.add_argument('--jepa_loss', type=float, default=0.0, help='JEPA 特徵 loss 的權重 λ（0 = 不加）')   # [特徵loss-jepa]\n"
    "parser.add_argument('--jepa_teacher', type=str, default='ema', help='老師：教授流程的 jepa.pt 路徑，或 ema（H-SAM 編碼器的 EMA）')   # [特徵loss-jepa]\n"
    "parser.add_argument('--jepa_code', type=str, default=os.path.expanduser('~/桌面/JEPA'), help='教授 jepa_expert_pipeline.py 所在資料夾')   # [特徵loss-jepa]\n",
)]
HELPER = '''class JepaBranch(nn.Module):   # [特徵loss-jepa] 訓練時的 JEPA 分支（推論時不用）
    def __init__(self, sam, teacher, code_dir):
        super().__init__()
        import copy
        sys.path.insert(0, code_dir)
        import jepa_expert_pipeline as JP                                   # 教授的程式（不修改）
        self.JP, self.cfg = JP, JP.Cfg()
        self.g = self.cfg.img // self.cfg.patch                             # 16×16 個區塊
        self.ema = teacher == 'ema'
        if self.ema:                                                         # FS-JEPA：H-SAM 編碼器的 EMA 複本
            self.teacher, tdim = copy.deepcopy(sam.image_encoder), 256
        else:                                                                # US-JEPA：固定的 JEPA 編碼器
            j = JP.JEPA(self.cfg)
            j.load_state_dict(torch.load(teacher, map_location='cpu'))
            self.teacher, tdim = j.tgt, self.cfg.dim
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.pred = JP.Predictor(self.g, 256, self.cfg.pred_dim, self.cfg.pred_depth, self.cfg.heads)   # 教授的 Predictor
        self.proj = nn.Linear(256, tdim)                                     # H-SAM 特徵 256 維 → 老師的維度

    @torch.no_grad()
    def targets(self, sam, x):                                              # 老師看完整影像 → (n, 256 個區塊, tdim)
        if self.ema:
            t = F.avg_pool2d(self.teacher(sam.preprocess(x))[0], 2).flatten(2).transpose(1, 2)
        else:
            t = self.teacher(F.interpolate(x[:, :1], size=(self.cfg.img, self.cfg.img), mode='bilinear', align_corners=False))
        return F.layer_norm(t, (t.shape[-1],))

    def loss(self, sam, x, rng):
        ctx, tgs = self.JP.U.sample_block_masks(self.g, rng, n_target=self.cfg.n_target)
        keep = torch.zeros(self.g * self.g, device=x.device)
        keep[torch.as_tensor(ctx, device=x.device)] = 1
        keep = F.interpolate(keep.view(1, 1, self.g, self.g), size=x.shape[-2:], mode='nearest')
        z = sam.image_encoder(sam.preprocess(x) * keep)[0]                  # 只看情境區塊（其他 = 0）
        z = F.avg_pool2d(z, z.shape[-1] // self.g).flatten(2).transpose(1, 2)   # (n, 256 個區塊, 256)
        h = self.targets(sam, x)
        ctx_t = torch.as_tensor(ctx, device=x.device)
        total = 0.0
        for t in tgs:
            tt = torch.as_tensor(t, device=x.device)
            total = total + F.smooth_l1_loss(self.proj(self.pred(z[:, ctx_t], ctx_t, tt)), h[:, tt])
        return total / len(tgs)

    @torch.no_grad()
    def ema_update(self, sam, m):
        for pt, pe in zip(self.teacher.parameters(), sam.image_encoder.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)


class AddGaussianNoise(object):
'''
TRAINER = [
    ("class AddGaussianNoise(object):\n", HELPER),
    ("    FEAT = args.feat_rot > 0   # [特徵loss]\n",
     "    FEAT = args.feat_rot > 0   # [特徵loss]\n"
     "    JB, JS = None, None   # [特徵loss-jepa] JEPA 分支、H-SAM 的 Sam 本體\n"
     "    if args.jepa_loss > 0:\n"
     "        if args.accum < 2:\n"
     "            raise ValueError('[特徵loss-jepa] --jepa_loss 只支援 --accum > 1')\n"
     "        JS = (model.module if hasattr(model, 'module') else model).sam\n"
     "        JB = JepaBranch(JS, args.jepa_teacher, args.jepa_code).to(next(model.parameters()).device)\n"
     "        optimizer.add_param_group({'params': [p for p in JB.parameters() if p.requires_grad]})   # 預測器一起更新\n"
     "        jrng = np.random.default_rng(args.seed)\n"
     "        logging.info(f'[特徵loss-jepa] λ = {args.jepa_loss}，老師 = {args.jepa_teacher}，預測器參數 {sum(p.numel() for p in JB.parameters() if p.requires_grad)}')\n"),
    ("        fg_sum = 0.0   # [特徵loss-star] 預測前景比例\n",
     "        fg_sum = 0.0   # [特徵loss-star] 預測前景比例\n"
     "        jepa_sum, jepa_n = 0.0, 0   # [特徵loss-jepa]\n"),
    ("                    if FEAT and args.feat_mode in ('tc', 'elastic'):   # [特徵loss-tc] [特徵loss-elastic] 兩個分支一起 backward\n",
     "                    if JB is not None:   # [特徵loss-jepa] 原本的 loss + λ·L_jepa（同一次 backward）\n"
     "                        lj = JB.loss(JS, image_batch[j], jrng)\n"
     "                        lc = lc + args.jepa_loss * lj\n"
     "                        jepa_sum, jepa_n = jepa_sum + float(lj.detach()) * len(idx), jepa_n + len(idx)\n"
     "                    if FEAT and args.feat_mode in ('tc', 'elastic'):   # [特徵loss-tc] [特徵loss-elastic] 兩個分支一起 backward\n"),
    ("                optimizer.step()\n"
     "                loss, loss_ce1, loss_dice1, loss_ce2, loss_dice2 = logs\n",
     "                optimizer.step()\n"
     "                if JB is not None and JB.ema:   # [特徵loss-jepa] EMA 老師：動量 0.996 → 1（教授程式的排程）\n"
     "                    JB.ema_update(JS, JB.cfg.ema_start + (1 - JB.cfg.ema_start) * iter_num / max_iterations)\n"
     "                loss, loss_ce1, loss_dice1, loss_ce2, loss_dice2 = logs\n"),
    ("        save_interval = 50 # int(max_epoch/6)\n",
     "        if JB is not None:   # [特徵loss-jepa]\n"
     "            logging.info(f'[特徵loss-jepa] epoch {epoch_num} JEPA loss 平均 {jepa_sum / max(jepa_n, 1):.4f}')\n"
     "        save_interval = 50 # int(max_epoch/6)\n"),
]


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[loss替換]' not in s:
        sys.exit(f'✗ {fn}：請先執行前面的 patch（patch_hsam_loss.py、patch_hsam_boundary2.py）')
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
        print(f'{fn}：已加入 --jepa_loss')
