"""
在已加入特徵 loss 的 H-SAM（patch_hsam_feat.py）再加一種模式：--feat_mode tc
  依 Bortsova et al., MICCAI 2019（Semi-supervised medical image segmentation via learning consistency
  under transformations，arXiv 1911.01218）的 transformation consistency（全部影像都有標註 = 論文的 SupTC）：
    - 同一個網路（共用權重）的兩個分支：f(T(x)) 與 T(f(x))，兩個分支都回傳梯度（不是固定目標）
    - 一致性 = 1 − soft IoU，背景與腫瘤兩類平均；soft IoU = Σ a·b / Σ (a + b − a·b)
    - λ = 1，不 ramp-up；與監督 loss 相加後一起 backward
  與論文不同處（H-SAM 架構或本研究需要）：
    - 轉換用旋轉 ±15°（與 Ψ8 相同；論文用彈性變形，並說明可用於其他轉換）
    - H-SAM 有兩個 decoder：一致性用與監督 loss 相同的比重 (1 − w)·decoder1 + w·decoder2
    - 只算兩邊都在影像內的像素
  兩個分支同時保留計算圖，顯示卡用量約為 2 倍，所以 tc 模型用 --accum 4（每份 4 張；逐張 loss 的值與 --accum 2 相同）
  --feat_mode target（預設）= patch_hsam_feat.py 原本的做法，不受影響
修改處皆標 [特徵loss]
用法（在 H-SAM 資料夾，先執行過 patch_hsam_feat.py）：python patch_hsam_feat_tc.py
"""
import sys

TAG = '[特徵loss-tc]'


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[特徵loss]' not in s:
        sys.exit(f'✗ {fn}：請先執行 python patch_hsam_feat.py')
    for a, b in pairs:
        if s.count(a) != 1:
            sys.exit(f'✗ {fn}：找不到要修改的位置（兩個檔案都沒有改動）\n{a}')
        s = s.replace(a, b)
    return s


TRAIN = [(
    "parser.add_argument('--feat_on', type=str, default='all', choices=['all', 'wcases'], help='all = 每張；wcases = 只算加權清單')   # [特徵loss]\n",
    "parser.add_argument('--feat_on', type=str, default='all', choices=['all', 'wcases'], help='all = 每張；wcases = 只算加權清單')   # [特徵loss]\n"
    "parser.add_argument('--feat_mode', type=str, default='target', choices=['target', 'tc'], help='target = 原預測當目標；tc = Bortsova 2019（兩分支都回傳梯度、soft IoU）')   # [特徵loss] [特徵loss-tc]\n",
)]

HELPER = '''def rot_tc_loss(model, x, o1, o2, w_dec2, angle, m, multimask_output, img_size):   # [特徵loss] [特徵loss-tc]
    """Bortsova 2019 的 transformation consistency：比較 f(T(x)) 與 T(f(x))，兩邊都回傳梯度
    C = 1 − 各類別平均的 soft IoU；回傳 (1/n) Σ m_i·C_i"""
    r1, r2, _, _ = model(_rot(x, angle, 'bilinear'), multimask_output, img_size, gt=None)

    def c(o, r):
        a = _rot(torch.softmax(o['low_res_logits'], dim=1), angle, 'bilinear')    # T(f(x))
        b = torch.softmax(r['low_res_logits'], dim=1)                            # f(T(x))
        v = (_rot(torch.ones_like(b[:, :1]), angle, 'nearest') > 0.5).float()    # 轉過後仍在影像內的像素
        inter = (v * a * b).flatten(2).sum(2)
        union = (v * (a + b - a * b)).flatten(2).sum(2)
        return 1 - ((inter + 1e-5) / (union + 1e-5)).mean(1)

    return (m * ((1 - w_dec2) * c(o1, r1) + w_dec2 * c(o2, r2))).mean()


class AddGaussianNoise(object):
'''

TRAINER = [
    ("class AddGaussianNoise(object):\n", HELPER),
    ("        logging.info(f'[特徵loss] 旋轉一致性 λ = {args.feat_rot}、±{args.feat_angle}°、影像 = {args.feat_on}')\n",
     "        logging.info(f'[特徵loss] 旋轉一致性 λ = {args.feat_rot}、±{args.feat_angle}°、影像 = {args.feat_on}、模式 = {args.feat_mode}')   # [特徵loss-tc]\n"),
    ("                    (lc * f).backward()\n"
     "                    if FEAT:   # [特徵loss] 監督 loss 的計算圖已釋放，再做轉過的那次\n",
     "                    if FEAT and args.feat_mode == 'tc':   # [特徵loss-tc] 兩個分支一起 backward\n"
     "                        ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                        names = [sampled_batch['case_name'][k] for k in idx.tolist()]\n"
     "                        lf = rot_tc_loss(model, image_batch[j], o1, o2, weight, ang, feat_m(names, image_batch.device), multimask_output, args.img_size)\n"
     "                        ((lc + args.feat_rot * lf) * f).backward()\n"
     "                        feat_sum, feat_n = feat_sum + float(lf) * len(idx), feat_n + len(idx)\n"
     "                    else:   # [特徵loss-tc] 以下與 patch_hsam_feat.py 相同\n"
     "                      (lc * f).backward()\n"
     "                      if FEAT:   # [特徵loss] 監督 loss 的計算圖已釋放，再做轉過的那次\n"),
    ("                loss.backward()\n"
     "                if FEAT:   # [特徵loss]\n",
     "                if FEAT and args.feat_mode == 'tc':   # [特徵loss-tc]\n"
     "                    ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                    lf = rot_tc_loss(model, image_batch, outputs1, outputs2, weight, ang, feat_m(sampled_batch['case_name'], image_batch.device), multimask_output, args.img_size)\n"
     "                    (loss + args.feat_rot * lf).backward()\n"
     "                    feat_sum, feat_n = feat_sum + float(lf) * image_batch.shape[0], feat_n + image_batch.shape[0]\n"
     "                else:   # [特徵loss-tc]\n"
     "                  loss.backward()\n"
     "                  if FEAT:   # [特徵loss]\n"),
]

new = {fn: prepare(fn, pairs) for fn, pairs in (('train.py', TRAIN), ('trainer.py', TRAINER))}
for fn, txt in new.items():
    if txt is None:
        print(f'{fn}：已修改過，略過')
    else:
        open(fn, 'w', encoding='utf-8').write(txt)
        print(f'{fn}：已加入 --feat_mode tc')
