"""
在已加入特徵 loss 的 H-SAM（patch_hsam_feat.py、patch_hsam_feat_tc.py 之後）再加兩種特徵 loss
（只支援 --accum > 1，與目前所有實驗相同）

1. --feat_mode elastic：Bortsova et al., MICCAI 2019（arXiv 1911.01218）原本的轉換——彈性變形
   - 每張影像 50% 不變、50% 彈性變形；位移場 = 每個像素 U(−1000, 1000)，再以標準差 100 像素的高斯平滑（512×512，與論文相同）
   - 影像用 bicubic 內插（論文為 spline），預測用最近鄰（與論文相同；只有被複製的像素有梯度）
   - 比較 T(f(x)) 與 f(T(x))，兩邊都回傳梯度；一致性 = 1 − soft IoU（背景、腫瘤平均）；λ = --feat_rot（論文 1）
   - 與論文不同：論文兩個分支各自轉換（t1、t2），這裡第一個分支固定不轉（就是監督 loss 那次 forward，保持監督 loss 與對照組相同）；
     H-SAM 有兩個 decoder，用與監督 loss 相同的比重
   - 兩個分支同時保留計算圖，用 --accum 4
   修改處標 [特徵loss-elastic]

2. --star β：Mirikharaji & Hamarneh, MICCAI 2018（arXiv 1806.08437）的星形先驗（對應 Ψ1 凸性）
   L_sh = Σ_p Σ_{q ∈ l_pc} B_pq · |y_p − P_p| · |P_p − P_q|，B_pq = 1（y_p = y_q）
   - 中心 c：從標註自動找（論文只說由標註自動找）；這裡用標註內離邊界最遠的點（距離轉換最大值，保證在腫瘤內）
   - l_pc 只看離 p 最近的 m = 6 個像素，方向量化成 d = 8 個（與論文相同）
   - 權重：論文 α = 1（CE）、β = 5；這裡 L_sh 以像素平均（與 CE 相同的正規化），預設 β = 5
   - 用到標註，只在訓練時算；兩個 decoder 用與監督 loss 相同的比重；不分加權清單，每張都算（÷ n）
   修改處標 [特徵loss-star]
用法（在 H-SAM 資料夾）：python patch_hsam_feat_more.py
"""
import sys

TAG = '[特徵loss-elastic]'


def prepare(fn, pairs):
    s = open(fn, encoding='utf-8').read()
    if TAG in s:
        return None
    if '[特徵loss-tc]' not in s:
        sys.exit(f'✗ {fn}：請先執行 python patch_hsam_feat.py、python patch_hsam_feat_tc.py')
    for a, b in pairs:
        if s.count(a) != 1:
            sys.exit(f'✗ {fn}：找不到要修改的位置（兩個檔案都沒有改動）\n{a}')
        s = s.replace(a, b)
    return s


TRAIN = [(
    "choices=['target', 'tc'], help='target = 原預測當目標；tc = Bortsova 2019（兩分支都回傳梯度、soft IoU）')   # [特徵loss] [特徵loss-tc]\n",
    "choices=['target', 'tc', 'elastic'], help='target = 原預測當目標；tc = Bortsova 2019 + 旋轉；elastic = Bortsova 2019 彈性變形')   # [特徵loss] [特徵loss-tc] [特徵loss-elastic]\n"
    "parser.add_argument('--star', type=float, default=0.0, help='星形先驗 loss 的權重 β（Mirikharaji 2018；0 = 不加）')   # [特徵loss-star]\n",
)]

HELPER = '''def _elastic_field(n, h, w, device, amp=1000.0, sigma=100.0):   # [特徵loss-elastic] 位移場（像素），U(−amp, amp) 再高斯平滑
    noise = (torch.rand(n, 2, h, w, device=device) * 2 - 1) * amp
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    g = torch.exp(-2 * (math.pi ** 2) * (sigma ** 2) * (fy ** 2 + fx ** 2))       # 高斯濾波器的頻率響應（週期邊界）
    return torch.fft.irfft2(torch.fft.rfft2(noise) * g, s=(h, w))


def _warp(t, disp, mode):   # [特徵loss-elastic] 依位移場取樣：out(p) = t(p + disp(p))；disp 為該解析度的像素
    n, _, h, w = t.shape
    if disp.shape[-2:] != (h, w):
        disp = F.interpolate(disp, size=(h, w), mode='bilinear', align_corners=False) * torch.tensor([h, w], device=t.device).view(1, 2, 1, 1) / disp.shape[-1]
    ys, xs = torch.meshgrid(torch.arange(h, device=t.device, dtype=t.dtype), torch.arange(w, device=t.device, dtype=t.dtype), indexing='ij')
    gy = (ys + disp[:, 0] + 0.5) / h * 2 - 1
    gx = (xs + disp[:, 1] + 0.5) / w * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    valid = ((gx.abs() <= 1) & (gy.abs() <= 1)).float().unsqueeze(1)
    return F.grid_sample(t, grid, mode=mode, padding_mode='zeros', align_corners=False), valid


def elastic_tc_loss(model, x, o1, o2, w_dec2, m, multimask_output, img_size):   # [特徵loss-elastic]
    """Bortsova 2019：比較 T(f(x)) 與 f(T(x))，T = 50% 不變 / 50% 彈性變形；1 − soft IoU（各類平均）"""
    n, _, h, w = x.shape
    disp = _elastic_field(n, h, w, x.device) * (torch.rand(n, 1, 1, 1, device=x.device) < 0.5).float()
    xt, _ = _warp(x, disp, 'bicubic')
    r1, r2, _, _ = model(xt, multimask_output, img_size, gt=None)

    def c(o, r):
        a, v = _warp(torch.softmax(o['low_res_logits'], dim=1), disp, 'nearest')      # T(f(x))
        b = torch.softmax(r['low_res_logits'], dim=1)                                  # f(T(x))
        inter = (v * a * b).flatten(2).sum(2)
        union = (v * (a + b - a * b)).flatten(2).sum(2)
        return 1 - ((inter + 1e-5) / (union + 1e-5)).mean(1)

    return (m * ((1 - w_dec2) * c(o1, r1) + w_dec2 * c(o2, r2))).mean()


_STAR_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]   # [特徵loss-star] 8 個方向（dy, dx），依角度 0°、45°…


def _shift(t, dy, dx):   # [特徵loss-star] out(p) = t(p + (dy, dx))，超出邊界補 0
    h, w = t.shape[-2:]
    out = torch.zeros_like(t)
    ys, ye, xs, xe = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        out[..., ys:ye, xs:xe] = t[..., ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def star_loss(logits, label, m=6):   # [特徵loss-star] Mirikharaji 2018，每張以像素平均，回傳 (n,)
    from scipy.ndimage import distance_transform_edt
    n, _, h, w = logits.shape
    P = torch.softmax(logits, dim=1)[:, 1]
    y = (label > 0).float()
    out = torch.zeros(n, device=logits.device)
    ys, xs = torch.meshgrid(torch.arange(h, device=logits.device), torch.arange(w, device=logits.device), indexing='ij')
    for i in range(n):
        gt = y[i].detach().cpu().numpy() > 0
        if not gt.any():
            continue
        dt = distance_transform_edt(gt)
        cy, cx = divmod(int(dt.argmax()), w)                                       # 中心 c：標註內離邊界最遠的點
        ang = torch.atan2((cy - ys).float(), (cx - xs).float())                    # p 指向 c 的角度
        k = torch.remainder(torch.round(ang / (math.pi / 4)), 8).long()           # 量化成 8 個方向
        reach = torch.maximum((cy - ys).abs(), (cx - xs).abs())                    # 沿該方向到 c 之前最多幾步
        base = (y[i] - P[i]).abs()                                                 # |y_p − P_p|
        tot = torch.zeros_like(P[i])
        for d, (dy, dx) in enumerate(_STAR_DIRS):
            sel = (k == d)
            for s in range(1, m + 1):
                ok = (sel & (reach >= s)).float()
                Pq, yq = _shift(P[i], dy * s, dx * s), _shift(y[i], dy * s, dx * s)
                tot = tot + ok * (y[i] == yq).float() * base * (P[i] - Pq).abs()
        out[i] = tot.mean()
    return out


class AddGaussianNoise(object):
'''

TRAINER = [
    ("class AddGaussianNoise(object):\n", HELPER),
    ("    FEAT = args.feat_rot > 0   # [特徵loss]\n",
     "    FEAT = args.feat_rot > 0   # [特徵loss]\n"
     "    if (args.feat_mode == 'elastic' and FEAT or args.star > 0) and args.accum < 2:   # [特徵loss-elastic] [特徵loss-star]\n"
     "        raise ValueError('--feat_mode elastic、--star 只支援 --accum > 1')\n"
     "    if args.star > 0:\n"
     "        logging.info(f'[特徵loss-star] 星形先驗 β = {args.star}（m = 6、d = 8）')\n"),
    ("        feat_sum, feat_n = 0.0, 0   # [特徵loss]\n",
     "        feat_sum, feat_n = 0.0, 0   # [特徵loss]\n"
     "        star_sum, star_n = 0.0, 0   # [特徵loss-star]\n"),
    ("                    lc = (1-weight)*l1 + (weight)*l2\n"
     "                    if FEAT and args.feat_mode == 'tc':   # [特徵loss-tc] 兩個分支一起 backward\n"
     "                        ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                        names = [sampled_batch['case_name'][k] for k in idx.tolist()]\n"
     "                        lf = rot_tc_loss(model, image_batch[j], o1, o2, weight, ang, feat_m(names, image_batch.device), multimask_output, args.img_size)\n",
     "                    lc = (1-weight)*l1 + (weight)*l2\n"
     "                    if args.star > 0:   # [特徵loss-star] 監督 loss 加上 β·L_sh（兩個 decoder 同比重，÷ n）\n"
     "                        ls = ((1 - weight) * star_loss(o1['low_res_logits'], low_res_label_batch[j]) + weight * star_loss(o2['low_res_logits'], label_batch[j])).mean()\n"
     "                        lc = lc + args.star * ls\n"
     "                        star_sum, star_n = star_sum + float(ls) * len(idx), star_n + len(idx)\n"
     "                    if FEAT and args.feat_mode in ('tc', 'elastic'):   # [特徵loss-tc] [特徵loss-elastic] 兩個分支一起 backward\n"
     "                        ang = args.feat_angle if iter_num % 2 == 0 else -args.feat_angle\n"
     "                        names = [sampled_batch['case_name'][k] for k in idx.tolist()]\n"
     "                        if args.feat_mode == 'elastic':   # [特徵loss-elastic]\n"
     "                            lf = elastic_tc_loss(model, image_batch[j], o1, o2, weight, feat_m(names, image_batch.device), multimask_output, args.img_size)\n"
     "                        else:\n"
     "                            lf = rot_tc_loss(model, image_batch[j], o1, o2, weight, ang, feat_m(names, image_batch.device), multimask_output, args.img_size)\n"),
    ("        if FEAT:   # [特徵loss]\n"
     "            logging.info(f'[特徵loss] epoch {epoch_num} 旋轉一致性平均 {feat_sum / max(feat_n, 1):.4f}')\n",
     "        if FEAT:   # [特徵loss]\n"
     "            logging.info(f'[特徵loss] epoch {epoch_num} 旋轉一致性平均 {feat_sum / max(feat_n, 1):.4f}')\n"
     "        if args.star > 0:   # [特徵loss-star]\n"
     "            logging.info(f'[特徵loss-star] epoch {epoch_num} 星形先驗平均 {star_sum / max(star_n, 1):.4f}')\n"),
]

new = {fn: prepare(fn, pairs) for fn, pairs in (('train.py', TRAIN), ('trainer.py', TRAINER))}
for fn, txt in new.items():
    if txt is None:
        print(f'{fn}：已修改過，略過')
    else:
        open(fn, 'w', encoding='utf-8').write(txt)
        print(f'{fn}：已加入 --feat_mode elastic、--star')
