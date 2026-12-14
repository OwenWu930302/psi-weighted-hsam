"""
換掉 / 加上分割 loss：Focal、Tversky、Boundary（H-SAM，BUSI）
  --seg_loss cedice（預設 = 與修改前完全相同）| focal | tversky | boundary
  只改「逐張 loss」（calc_loss_per_case，即 ctrl 與 Ψ 專家用的那條路），所以需要 --per_case_loss 或 --wcases
  focal    Lin et al., ICCV 2017（arXiv 1708.02002）
           CE 項換成 focal loss：FL = −α_t (1 − p_t)^γ log p_t，γ = 2；α 用 H-SAM 原作者 utils.Focal_loss 的預設
           （背景 0.25、腫瘤 0.75），一樣逐張取像素平均；Dice 項不變
  tversky  Salehi et al., MLMI 2017（arXiv 1706.05721）
           Dice 項裡的腫瘤類換成 1 − Tversky：TI = TP / (TP + α·FP + β·FN)，α = 0.3、β = 0.7（論文最佳）；
           背景類維持原本的 Dice，兩類平均（與原本 DiceLoss 的結構相同）；CE 項不變
  boundary Kervadec et al., MIDL 2019 / MedIA 2021（arXiv 1812.07032）
           L = (1 − α)·原本的 loss（CE + Dice）+ α·L_B，L_B = 每張像素平均 φ_G · s_腫瘤
           φ_G = 標註的帶號距離（腫瘤內為負、外為正，與官方 one_hot2dist 相同），以 256×256 的像素為單位
           α 從 0.01 開始，每個 epoch 加 0.01（論文的 rebalance），最大 0.99（論文：原本的 loss 權重不會變成 0）
修改處標 [loss替換]
用法（在 H-SAM 資料夾）：python patch_hsam_loss.py
"""
import sys

TAG = '[loss替換]'
TRAIN = [(
    "parser.add_argument('--per_case_loss', action='store_true', help='對照組：逐張 loss、權重全為 1')   # [Ψ加權]\n",
    "parser.add_argument('--per_case_loss', action='store_true', help='對照組：逐張 loss、權重全為 1')   # [Ψ加權]\n"
    "parser.add_argument('--seg_loss', default='cedice', choices=['cedice', 'focal', 'tversky', 'boundary'],\n"
    "                    help='分割 loss：cedice = 原本的 CE + Dice；focal / tversky / boundary 見 patch_hsam_loss.py')   # [loss替換]\n",
)]
TRAINER = [
    ("def calc_loss_per_case(outputs, label_batch, n_classes, dice_weight, w):   # [Ψ加權] 逐張計算，再加權平均（÷ n）\n"
     "    low_res_logits = outputs['low_res_logits']\n"
     "    ce = F.cross_entropy(low_res_logits, label_batch[:].long(), reduction='none').flatten(1).mean(1)   # 每張的 CE（像素平均）\n",
     "SEG = dict(loss='cedice', alpha=0.0)   # [loss替換] 由 trainer 設定；alpha = boundary 的權重（每個 epoch 更新）\n"
     "\n"
     "\n"
     "def _signed_dist(label_batch):   # [loss替換] 標註的帶號距離 φ_G（腫瘤內為負、外為正），以 256×256 的像素為單位\n"
     "    from scipy.ndimage import distance_transform_edt as edt\n"
     "    lab = label_batch.detach().cpu().numpy() > 0\n"
     "    out = np.zeros(lab.shape, np.float32)\n"
     "    for k, pos in enumerate(lab):\n"
     "        if pos.any():                                            # 與官方 one_hot2dist 相同；沒有腫瘤時為 0\n"
     "            neg = ~pos\n"
     "            out[k] = edt(neg) * neg - (edt(pos) - 1) * pos\n"
     "    return torch.from_numpy(out * (256.0 / lab.shape[-1])).to(label_batch.device)\n"
     "\n"
     "\n"
     "def calc_loss_per_case(outputs, label_batch, n_classes, dice_weight, w):   # [Ψ加權] 逐張計算，再加權平均（÷ n）\n"
     "    low_res_logits = outputs['low_res_logits']\n"
     "    ce = F.cross_entropy(low_res_logits, label_batch[:].long(), reduction='none').flatten(1).mean(1)   # 每張的 CE（像素平均）\n"
     "    if SEG['loss'] == 'focal':   # [loss替換] CE → focal（γ = 2；α 同 H-SAM utils.Focal_loss：背景 0.25、腫瘤 0.75）\n"
     "        lp = F.log_softmax(low_res_logits, dim=1).gather(1, label_batch[:].long().unsqueeze(1)).squeeze(1)\n"
     "        a_t = torch.where(label_batch > 0, 0.75, 0.25).to(lp.dtype)\n"
     "        ce = (-a_t * (1 - lp.exp()) ** 2 * lp).flatten(1).mean(1)\n"),
    ("        dice = dice + (1 - (2 * inter + 1e-5) / (z_sum + y_sum + 1e-5))\n",
     "        if SEG['loss'] == 'tversky' and i > 0:   # [loss替換] 腫瘤類：1 − TP / (TP + 0.3·FP + 0.7·FN)\n"
     "            fp, fn = (s * (1 - t)).flatten(1).sum(1), ((1 - s) * t).flatten(1).sum(1)\n"
     "            dice = dice + (1 - (inter + 1e-5) / (inter + 0.3 * fp + 0.7 * fn + 1e-5))\n"
     "            continue\n"
     "        dice = dice + (1 - (2 * inter + 1e-5) / (z_sum + y_sum + 1e-5))\n"),
    ("    loss_i = (1 - dice_weight) * ce + dice_weight * dice\n"
     "    return (w * loss_i).mean(), ce.mean(), dice.mean()\n",
     "    loss_i = (1 - dice_weight) * ce + dice_weight * dice\n"
     "    if SEG['loss'] == 'boundary':   # [loss替換] (1 − α)·原本的 loss + α·L_B\n"
     "        lb = (prob[:, 1] * _signed_dist(label_batch)).flatten(1).mean(1)\n"
     "        loss_i = (1 - SEG['alpha']) * loss_i + SEG['alpha'] * lb\n"
     "    return (w * loss_i).mean(), ce.mean(), dice.mean()\n"),
    ("    FEAT = args.feat_rot > 0   # [特徵loss]\n",
     "    FEAT = args.feat_rot > 0   # [特徵loss]\n"
     "    SEG['loss'] = args.seg_loss   # [loss替換]\n"
     "    if args.seg_loss != 'cedice':\n"
     "        if not PER_CASE:\n"
     "            raise ValueError('[loss替換] --seg_loss 需要 --per_case_loss 或 --wcases')\n"
     "        logging.info(f'[loss替換] 分割 loss = {args.seg_loss}')\n"),
    ("    for epoch_num in iterator:\n"
     "        n_w, n_all = 0, 0   # [Ψ加權]\n",
     "    for epoch_num in iterator:\n"
     "        if args.seg_loss == 'boundary':   # [loss替換] rebalance：α 從 0.01 起每個 epoch 加 0.01，最大 0.99\n"
     "            SEG['alpha'] = min(0.99, 0.01 * (epoch_num + 1))\n"
     "            logging.info(f'[loss替換] epoch {epoch_num} boundary α = {SEG[\"alpha\"]:.2f}')\n"
     "        n_w, n_all = 0, 0   # [Ψ加權]\n"),
]


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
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
        print(f'{fn}：已加入 --seg_loss')
