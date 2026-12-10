"""
在 H-SAM 的 train.py、trainer.py 加入特徵 loss：旋轉一致性（Ψ8 的可微分版本）
（先執行 patch_hsam_weighted.py、patch_hsam_accum.py，再執行本檔）
  --feat_rot λ        特徵 loss 的權重（預設 0 = 不加，與原本完全相同）
  --feat_angle 15     旋轉角度（度），與 Ψ8 相同；偶數 iteration 轉 +15°、奇數轉 −15°（不多用亂數）
  --feat_on all       all = batch 內每張都算；wcases = 只算加權清單的影像（需 --wcases）
  總 loss = 監督 loss（官方 / 逐張 / Ψ 加權，不變）+ λ · L_rot
    L_rot = (1/n) Σ_i m_i · [(1 − w)·C(decoder1) + w·C(decoder2)]，w = 0.6^(0.99^epoch)（與監督 loss 相同的兩個 decoder 比重）
    C = 1 − soft Dice（原預測 p，轉 θ 後的預測再轉回 −θ 的 q），只算兩次都在影像內的像素
    原預測 p 當目標（不回傳梯度），只更新轉過的那一次（Ψ8 是 1 − Dice(原預測, 轉回的預測)，這裡讓它變小）
    不用標註：轉過的那次 forward 傳 gt=None（H-SAM 的 512 decoder 本來就沒有用到 gt）
  記憶體：監督 loss 先 backward 釋放計算圖，再做轉過的那次 forward / backward，顯示卡用量與原本相同，時間約 1.8 倍
修改處皆標 [特徵loss]
用法（在 H-SAM 資料夾）：python patch_hsam_feat.py
"""
import sys

TAG = '[特徵loss]'


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[梯度累積]' not in s and fn == 'trainer.py':
        sys.exit('✗ trainer.py：請先執行 python patch_hsam_weighted.py、python patch_hsam_accum.py')
    for a, b in pairs:
        if s.count(a) != 1:
            sys.exit(f'✗ {fn}：找不到要修改的位置（兩個檔案都沒有改動）\n{a}')
        s = s.replace(a, b)
    return s


TRAIN = [(
    "help='同一個 batch 分成幾份 forward/backward（顯示卡記憶體不足時）')   # [梯度累積]\n",
    "help='同一個 batch 分成幾份 forward/backward（顯示卡記憶體不足時）')   # [梯度累積]\n"
    "parser.add_argument('--feat_rot', type=float, default=0.0, help='旋轉一致性 loss 的權重 λ（0 = 不加）')   # [特徵loss]\n"
    "parser.add_argument('--feat_angle', type=float, default=15.0, help='旋轉角度（度）')   # [特徵loss]\n"
    "parser.add_argument('--feat_on', type=str, default='all', choices=['all', 'wcases'], help='all = 每張；wcases = 只算加權清單')   # [特徵loss]\n",
)]

HELPER = '''def _rot(t, deg, mode):   # [特徵loss] 以影像中心旋轉 deg 度（可微分），外面補 0
    a = math.radians(deg)
    th = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]], dtype=t.dtype, device=t.device)
    g = F.affine_grid(th.unsqueeze(0).expand(t.shape[0], 2, 3), list(t.shape), align_corners=False)
    return F.grid_sample(t, g, mode=mode, padding_mode='zeros', align_corners=False)


def rot_consistency_loss(model, x, o1, o2, w_dec2, angle, m, multimask_output, img_size):   # [特徵loss]
    """旋轉一致性 = Ψ8 的可微分版本（不用標註）。回傳 (1/n) Σ m_i·C_i，C = 1 − soft Dice(原預測, 轉回的預測)"""
    r1, r2, _, _ = model(_rot(x, angle, 'bilinear'), multimask_output, img_size, gt=None)

    def c(o, r):
        p = torch.softmax(o['low_res_logits'].detach(), dim=1)[:, 1:2]
        q = _rot(torch.softmax(r['low_res_logits'], dim=1)[:, 1:2], -angle, 'bilinear')
        v = (_rot(_rot(torch.ones_like(p), angle, 'nearest'), -angle, 'nearest') > 0.5).float()
        inter = (v * p * q).flatten(1).sum(1)
        den = (v * p * p).flatten(1).sum(1) + (v * q * q).flatten(1).sum(1)
        return 1 - (2 * inter + 1e-5) / (den + 1e-5)

    return (m * ((1 - w_dec2) * c(o1, r1) + w_dec2 * c(o2, r2))).mean()


class AddGaussianNoise(object):
'''

TRAINER = [
    ("class AddGaussianNoise(object):\n", HELPER),
    ("    PER_CASE = bool(args.wcases) or args.per_case_loss   # [Ψ加權] 不給選項時走官方原本的 loss\n",
     "    PER_CASE = bool(args.wcases) or args.per_case_loss   # [Ψ加權] 不給選項時走官方原本的 loss\n"
     "    FEAT = args.feat_rot > 0   # [特徵loss]\n"
     "    if FEAT and args.feat_on == 'wcases' and not WSET:\n"
     "        raise ValueError('[特徵loss] --feat_on wcases 需要 --wcases')\n"
     "    if FEAT:\n"
     "        logging.info(f'[特徵loss] 旋轉一致性 λ = {args.feat_rot}、±{args.feat_angle}°、影像 = {args.feat_on}')\n"
     "    feat_m = lambda names, dev: torch.tensor([1.0 if args.feat_on == 'all' or n in WSET else 0.0 for n in names], device=dev)   # [特徵loss] 每張是否計算\n"),
    ("        n_w, n_all = 0, 0   # [Ψ加權]\n",
     "        n_w, n_all = 0, 0   # [Ψ加權]\n"
     "        feat_sum, feat_n = 0.0, 0   # [特徵loss]\n"),
    ("                    (lc * f).backward()\n",
     "                    (lc * f).backward()\n"
     "                    if FEAT:   # [特徵loss] 監督 loss 的計算圖已釋放，再做轉過的那次\n"
     "                        ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                        names = [sampled_batch['case_name'][k] for k in idx.tolist()]\n"
     "                        lf = rot_consistency_loss(model, image_batch[j], o1, o2, weight, ang, feat_m(names, image_batch.device), multimask_output, args.img_size)\n"
     "                        (args.feat_rot * lf * f).backward()\n"
     "                        feat_sum, feat_n = feat_sum + float(lf) * len(idx), feat_n + len(idx)\n"),
    ("                loss.backward()\n",
     "                loss.backward()\n"
     "                if FEAT:   # [特徵loss]\n"
     "                    ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                    lf = rot_consistency_loss(model, image_batch, outputs1, outputs2, weight, ang, feat_m(sampled_batch['case_name'], image_batch.device), multimask_output, args.img_size)\n"
     "                    (args.feat_rot * lf).backward()\n"
     "                    feat_sum, feat_n = feat_sum + float(lf) * image_batch.shape[0], feat_n + image_batch.shape[0]\n"),
    ("        save_interval = 50 # int(max_epoch/6)\n",
     "        if FEAT:   # [特徵loss]\n"
     "            logging.info(f'[特徵loss] epoch {epoch_num} 旋轉一致性平均 {feat_sum / max(feat_n, 1):.4f}')\n"
     "        save_interval = 50 # int(max_epoch/6)\n"),
]

new = {fn: prepare(fn, pairs) for fn, pairs in (('train.py', TRAIN), ('trainer.py', TRAINER))}
for fn, txt in new.items():
    if txt is None:
        print(f'{fn}：已修改過，略過')
    else:
        open(fn, 'w', encoding='utf-8').write(txt)
        print(f'{fn}：已加入特徵 loss')
