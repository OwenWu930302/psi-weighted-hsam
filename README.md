# Ψ-weighted H-SAM：BUSI

**BUSI 的 Ψ 加權實驗分成兩個模型：[psi-weighted-ukan](https://github.com/OwenWu930302/psi-weighted-ukan)（U-KAN）｜psi-weighted-hsam（H-SAM，本倉庫）**
討論用的追加實驗（資料增強、Dropout、失敗診斷）：[psi-discussion/busi](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)

在 SAM 類模型上重做 [psi-weighted-ukan](https://github.com/OwenWu930302/psi-weighted-ukan)（U-KAN）的 Ψ 加權實驗：
baseline 的訓練集預測算出 Ψ，取 Ψ 最明顯的影像 loss × 3（÷ n），比較對照組與專家。分析一律用最後一個 epoch（last）。

**結論**
1. H-SAM 的 baseline 比 U-KAN 好：同樣在 256×256 計算，測試集 Dice 0.829（U-KAN base2 0.782）。
2. Ψ 在 H-SAM 上抓困難影像的能力比在 U-KAN 上好：訓練集三個 Ψ 都顯著（Ψ8 AUC 0.84），測試集 Ψ8 抓到全部 12 張低分影像。
3. 但 Ψ 加權沒有提升整體：三個專家相對對照組 −0.003 到 −0.005（Ψ8 p = 0.047，方向是下降）。
4. Ψ8 專家在低分 12 張上 +0.058（8 張升、1 張降，p = 0.012），但被誤挑的 40 張正常影像略降，整體抵銷。
5. H-SAM 的 12 張低分影像中有 11 張也是 U-KAN 的低分影像；`benign (247)`、`benign (116)` 在所有模型都是 0。困難的是影像本身，不是特定模型。
6. **8 個模型（U-KAN 3 個、H-SAM 5 個）全部 Dice < 0.1 的有 3 張：`benign (247)`、`benign (116)`、`malignant (106)`**（`malignant (105)` 8 個中 7 個 < 0.1）。全部 < 0.5 的有 10 張（第 6 節）。
7. 教授的 failure_diagnostics.py：H-SAM baseline 的 12 張失敗 = 6 張 delineation + 6 張 missed，沒有 wrong-choice；梯度對齊與 U-KAN **相反**：Ψ8、Ψ6 的加權清單與失敗影像同方向（rho_G +0.41、+0.55，隨機對照 −0.24、−0.33），Ψ1 的清單無關（−0.05）；與 Ψ8 專家在低分影像上 +0.058 一致（第 7 節）。
8. 推論時換模型：只看 H-SAM 的 Ψ8，超過門檻（訓練集第 50–90 百分位）就改用 U-KAN，每個門檻都比只用 H-SAM 差（−0.019 到 −0.036）；實驗與所有模型的比較長條圖在 [psi-discussion 第 10 節](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)。
9. **6 種 loss**（第 8 節，每種都附論文出處）：一致性類（旋轉、彈性變形）整體略升、困難影像明顯改善；**Ψ 加權與旋轉一致性可以疊加**，Ψ1、Ψ8 加上旋轉一致性後都比只加權顯著更好（+0.013，p = 0.015；+0.016，p = 0.008），**目前整體最高是 Ψ8 加權 + 旋轉一致性 0.8388**；星形先驗整體顯著下降（−0.010、−0.013）；老師指定的 Focal、Tversky、Boundary 只差 ±0.007，都不顯著。
10. **Ψ 門檻挑出來的影像（prominent）加權後有沒有變好**（第 9 節）：同一種 loss 下，加權讓 prominent 影像大多上升（+0.004 到 +0.024），但沒有一個顯著，Tversky 最接近（+0.024，p = 0.067）；梯度檢驗也顯示 Ψ8 清單和隨機清單的方向幾乎一樣。

## 模型與公平性

| 項目 | 內容 |
|---|---|
| 模型 | **H-SAM**：Cheng et al., *Unleashing the Potential of SAM for Medical Adaptation via Hierarchical Decoding*, CVPR 2024（[論文](https://arxiv.org/abs/2403.18271)、[程式](https://github.com/Cccccczh404/H-SAM)，MIT，commit `5bdf491`） |
| 預訓練權重 | SAM ViT-B（`sam_vit_b_01ec64.pth`，只用自然影像預訓練，沒有看過 BUSI） |
| prompt | **不用任何 prompt**（點、框、遮罩皆為 `None`，訓練與測試相同）。標註只用在 loss，不進入模型計算 |
| 切分 | 與 U-KAN 相同：`train_test_split(test_size=0.2, random_state=2981)`，訓練 517 / 測試 130 |
| 設定 | 官方 README 的單一類別（PROMISE12）指令：ViT-B、512×512、LoRA rank 5、AdamW、warmup、lr 0.0026、dice 0.9、250 epoch、batch 8 × n_gpu 2 = 16、seed 2345 |
| 評估 | 官方推論（stage 3 = 兩個 decoder 平均），逐張 Dice 在原始解析度計算；另存 `dice256`（縮到 256×256，與 U-KAN 相同）只用來和 U-KAN 比較 |

為什麼選 H-SAM：同行審查（CVPR 2024）、原作者設計就不用 prompt、從公開 SAM 權重開始。
SAMUS / AutoSAMUS（MICCAI 2024）雖有 BUSI 設定，但 AutoSAMUS 要先載入以 point prompt 訓練的 SAMUS，作者提供的 SAMUS 權重又是用包含 BUSI（不同切分）的 US30K 訓練，可能看過測試影像，所以不採用。

**與官方不同的地方**（修改處皆標註，不給選項時與原版相同）

| 項目 | 原因 | 程式 |
|---|---|---|
| `--dataset Synapse` | 官方 README 的 PROMISE12 指令寫 `PROMISE`，但官方 `train.py` 只接受 `Synapse`（只是程式內的名稱） | — |
| 測試時直接縮到 512 | 官方 `test.py` 的 `input_size` 預設 224 是給 Synapse 的；BUSI 訓練時由原圖直接縮到 512 | [predict_hsam.py](hsam_extension/predict_hsam.py) |
| 梯度累積 `--accum 2` `[梯度累積]` | RTX 4080（16 GB）放不下 batch 16：同一個 batch 16 分 2 份 forward / backward 後更新一次，batch、迭代次數、學習率不變。只有 baseline 的 Dice（官方為整批計算）與第二個 decoder 的隨機雜訊強度改為每份各自計算 | [patch_hsam_accum.py](hsam_extension/patch_hsam_accum.py) |
| 逐張 loss `[Ψ加權]` | 官方 Dice 是整個 batch 一起算，無法逐張加權；改成逐張計算 L = (1/n) Σ w_i · L_i。即使權重全為 1 也和官方不同，所以另有對照組 | [patch_hsam_weighted.py](hsam_extension/patch_hsam_weighted.py) |

## 模型

| 模型 | loss | 加權清單 |
|---|---|---|
| `busi_HSAM_base` | 官方（batch Dice） | — |
| `busi_HSAM_ctrl`（對照組） | 逐張，權重全為 1 | — |
| `busi_HSAM_psi1w3n` | 逐張，清單 × 3、÷ n | Ψ1 凸包比，155 張 |
| `busi_HSAM_psi6w3n` | 同上 | Ψ6 連通元件，64 張 |
| `busi_HSAM_psi8w3n` | 同上 | Ψ8 旋轉一致性，155 張 |

## 1. 每個模型的分數 — [models_BUSI.csv](results/analysis/models_BUSI.csv)

| 模型 | 測試集 130 | 其他 118 | 低分 12 | U-KAN 低分 15 | 那 9 張 | 訓練集 517 | 差距 | 測試集（256×256） |
|---|---|---|---|---|---|---|---|---|
| base | **0.8295** | 0.8953 | 0.1817 | 0.3221 | 0.2554 | 0.9042 | 0.075 | 0.8292 |
| ctrl | 0.8280 | 0.8950 | 0.1698 | 0.2671 | 0.1585 | 0.9267 | 0.099 | 0.8281 |
| psi1w3n | 0.8246 | 0.8892 | 0.1897 | 0.3316 | 0.2591 | 0.9222 | 0.098 | 0.8244 |
| psi6w3n | 0.8231 | 0.8890 | 0.1751 | 0.2522 | 0.1236 | 0.9188 | 0.096 | 0.8228 |
| psi8w3n | 0.8230 | 0.8834 | **0.2282** | 0.3027 | 0.2036 | 0.9223 | 0.099 | 0.8233 |

- 低分 12 = baseline（`busi_HSAM_base`）測試集 Dice < 0.5（`low_dice`，第 4 節）；其他 118 = 測試集其餘。
- U-KAN 低分 15、那 9 張：psi-weighted-ukan 的定義（U-KAN `seed2981` Dice < 0.5；`moved_busi_dice02.csv`）。差距 = 訓練集 − 測試集。
- 對照 U-KAN（256×256）：base2 0.782、加平移增強 0.818（[psi-discussion](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)）。

**U-KAN 與 H-SAM 的對照組比較**（測試集 130 張，都在 256×256 計算）— [compare_UKAN_HSAM_BUSI.csv](results/analysis/compare_UKAN_HSAM_BUSI.csv)

Ψ 實驗比較的是「對照組 → 專家」，所以這裡比兩邊的對照組：U-KAN 的對照組是 `base2`（官方設定），H-SAM 的對照組是 `ctrl`（逐張 loss、權重 1）。

![U-KAN vs H-SAM control](results/analysis/compare_UKAN_HSAM_BUSI.png)

| 對照組 | 平均 Dice | 中位數 | Dice < 0.5 | Dice < 0.1 | Dice ≥ 0.9 |
|---|---|---|---|---|---|
| U-KAN `base2` | 0.782 | 0.912 | 19 | 9 | 70 |
| H-SAM `ctrl` | **0.828** | 0.926 | **14** | 5 | **82** |

- H-SAM 對照組高 0.046：82 張較好、45 張較差、3 張相同（逐張 Wilcoxon p = 4.1e-5）。
- 右圖每個點 = 一張測試影像，橫軸 U-KAN、縱軸 H-SAM；點在虛線上方 = H-SAM 較好。左上 = 只有 H-SAM 做得到（6 張），右下 = 只有 U-KAN 做得到（`malignant (60)`），× = 8 個模型都 < 0.1 的 4 張（第 6 節）。
- 兩者在預訓練、解析度（256 / 512）、資料增強上同時不同，無法歸因於單一因素；U-KAN 加平移增強後為 0.818（[psi-discussion](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)）。CSV 另附 U-KAN shift 與 H-SAM base。程式：[compare_ukan_hsam.py](hsam_extension/compare_ukan_hsam.py)。

**成對比較（逐張 Wilcoxon）** — [models_BUSI_compare.csv](results/analysis/models_BUSI_compare.csv)

| 比較 | 測試集 130 | p | 低分 12 | p |
|---|---|---|---|---|
| base → ctrl（逐張 loss 本身） | −0.0014 | 0.29 | −0.0119 | 0.91 |
| ctrl → psi1w3n | −0.0034 | 0.29 | +0.0200 | 0.43 |
| ctrl → psi6w3n | −0.0050 | 0.52 | +0.0053 | 0.92 |
| ctrl → psi8w3n | −0.0051 | 0.047 | **+0.0584** | **0.012** |
| base → psi8w3n | −0.0065 | 0.50 | +0.0465 | 0.16 |

## 2. Ψ 篩選與加權清單 — [weight_lists/](weight_lists/)

用 baseline 對訓練集 517 張的預測算 Ψ（不看標註），與 baseline 的訓練集 Dice 比較；低分組 = Dice ≤ 0.9067（後 30%，155 張）。規則同 psi-weighted-ukan（[screen_hsam.py](hsam_extension/screen_hsam.py)）。

| Ψ | AUC | p | 規則 | 清單 |
|---|---|---|---|---|
| Ψ1 凸包比 | 0.792 | 9.3e-26 | 前 30%（≥ 1.06001） | 155 |
| Ψ6 連通元件 | 0.561 | 1.5e-4 | > 0 | 64 |
| Ψ8 旋轉一致性 | 0.838 | 3.0e-34 | 前 30%（≥ 0.0594595） | 155 |
| Ψ7 拓撲環 | 0.487 | 0.38 | 不顯著 | — |

H-SAM 沒有把訓練集背起來（訓練集 Dice 0.90，U-KAN 0.97），所以 Ψ 在訓練集上分得出好壞。

## 3. 訓練集：被加權的影像有沒有變好 — [weighted_cases_BUSI_summary.csv](results/analysis/weighted_cases_BUSI_summary.csv)

| 專家 | 加權張數 | 加權影像 ctrl → 專家 | 升 / 降 | 未加權影像 Δ | 加權 − 未加權 |
|---|---|---|---|---|---|
| Ψ1 | 155 | 0.9027 → 0.9123（+0.0096） | 110 / 45 | −0.0106 | +0.020 |
| Ψ6 | 64 | 0.8971 → 0.9268（+0.0297） | 52 / 12 | −0.0133 | +0.043 |
| Ψ8 | 155 | 0.8928 → 0.9037（+0.0109） | 98 / 57 | −0.0110 | +0.022 |

全部 p < 0.001。與 U-KAN 相同：×3 讓清單上的影像擬合得更好，其他訓練影像略降。逐張：[weighted_cases_BUSI.csv](results/analysis/weighted_cases_BUSI.csv)、[weighted_cases_BUSI_all.csv](results/analysis/weighted_cases_BUSI_all.csv)、[weighted_cases_BUSI_compare.csv](results/analysis/weighted_cases_BUSI_compare.csv)。

## 4. 測試集：Ψ 挑到的影像 vs 真正低分的影像

![H-SAM test Dice](results/analysis/test_BUSI_dice_hist.png)

- **low_dice**：baseline（`busi_HSAM_base`）測試集 Dice < 0.5，12 張（5 張 < 0.1）。由 baseline 定義，與對照組 ctrl 是不同模型。
- **prominent**：baseline 的 Ψ 超過訓練清單的門檻（不看標註）。hit = prominent 且 low_dice；false_pick = prominent 但不是 low_dice。

**(a) Ψ 挑了幾張、挑到幾張低分** — [test_BUSI_selection.csv](results/analysis/test_BUSI_selection.csv)

| 專家 | 門檻 | prominent | hit | false_pick | missed | coverage | precision |
|---|---|---|---|---|---|---|---|
| Ψ1 | ≥ 1.06001 | 41 | 9 | 32 | 3 | 9/12 = 0.75 | 9/41 = 0.22 |
| Ψ6 | > 0 | 24 | 7 | 17 | 5 | 7/12 = 0.58 | 7/24 = 0.29 |
| Ψ8 | ≥ 0.0594595 | 52 | 12 | 40 | 0 | **12/12 = 1.00** | 12/52 = 0.23 |

**(b) 對照組 ctrl → 專家，Δ（升 / 降）** — [test_BUSI_summary.csv](results/analysis/test_BUSI_summary.csv)

| 專家 | all（130） | prominent | low_dice（12） | false_pick |
|---|---|---|---|---|
| Ψ1 | −0.0034（60 / 67） | +0.0088（18 / 22） | +0.0200（6 / 3） | +0.0052（13 / 19） |
| Ψ6 | −0.0050（61 / 67） | −0.0265（11 / 12） | +0.0053（6 / 4） | −0.0261（8 / 9） |
| Ψ8 | −0.0051（55 / 72），p = 0.047 | +0.0079（26 / 23） | **+0.0584（8 / 1），p = 0.012** | −0.0073（18 / 22） |

- Ψ8 在低分影像上有改善，但挑到的 52 張中 40 張原本就不差，這些影像略降，整個測試集反而 −0.005。
- 共 12 個比較，p = 0.012 未經多重比較校正，只能視為方向。逐張：[test_BUSI_percase.csv](results/analysis/test_BUSI_percase.csv)。

## 5. 低分影像 — [low_dice_BUSI_wide.csv](results/analysis/low_dice_BUSI_wide.csv)

H-SAM 的 12 張低分與 U-KAN 的 15 張低分，每個模型的 Dice（[low_dice_BUSI_summary.csv](results/analysis/low_dice_BUSI_summary.csv) 為各組平均）：

| 組別 | 張數 | U-KAN seed2981 | base | ctrl | psi1w3n | psi6w3n | psi8w3n |
|---|---|---|---|---|---|---|---|
| H-SAM 低分 | 12 | 0.182 | 0.182 | 0.170 | 0.190 | 0.175 | 0.228 |
| 兩個模型都低分 | 11 | 0.122 | 0.174 | 0.142 | 0.200 | 0.179 | 0.203 |
| 只有 H-SAM 低分 | 1 | 0.849 | 0.265 | 0.479 | 0.078 | 0.133 | 0.502 |
| 只有 U-KAN 低分 | 4 | 0.134 | 0.729 | 0.612 | 0.694 | 0.454 | 0.576 |
| 那 9 張 | 9 | 0.021 | 0.255 | 0.159 | 0.259 | 0.124 | 0.204 |

- 12 張中 11 張也是 U-KAN 的低分；只有 `malignant (60)` 是 H-SAM 獨有（U-KAN 0.85）。
- U-KAN 低分但 H-SAM 正常的 4 張：`benign (353)` 0.90、`benign (367)` 0.79、`benign (315)` 0.68、`benign (236)` 0.54。
- `benign (247)`、`benign (116)` 在 U-KAN 與 5 個 H-SAM 模型都是 0；那 9 張 H-SAM 平均 0.26，比 U-KAN（0.02）好，但仍遠低於其他影像。

## 6. 疊合圖：哪些影像真的太難 — [hard_cases_BUSI.csv](results/analysis/hard_cases_BUSI.csv)

上面 16 張低分影像（H-SAM 或 U-KAN 低分），U-KAN 3 個模型（seed2981 best、base2、shift）與 H-SAM 5 個模型的預測。
全部縮到 256×256 計算 Dice（H-SAM 的數字因此與第 5 節略有差異）。程式：[overlay_hsam_ukan.py](hsam_extension/overlay_hsam_ukan.py)。

![低分影像一覽](results/examples/low_dice_overview.jpg)

一覽圖每列一張影像：原圖、U-KAN seed2981、U-KAN shift、H-SAM base、H-SAM psi8w3n（綠 = 標註、紅 = 預測、黃字 = Dice）。
每張影像 8 個模型的完整圖在 [results/examples/low_dice/](results/examples/low_dice/)（上列：原圖、標註、U-KAN 三個；下列：H-SAM 五個）。

| 組別 | 影像 | 8 個模型的 Dice | 圖上看到的 |
|---|---|---|---|
| **全部 < 0.1（真的太難）** | `benign (247)`、`benign (116)`、`malignant (106)`、`malignant (105)`（7 / 8） | 0.00–0.20 | 腫瘤很小或貼在影像邊緣（116、105），或旁邊有更明顯的暗區（106、247）；兩種架構都沒找到，各自圈了別的地方 |
| **全部 < 0.5，錯法一樣** | `benign (299)`、`malignant (116)`、`benign (131)`、`benign (408)` | 0.06–0.48 | 所有模型的輪廓幾乎相同：圈到相鄰的暗區或聲影（299、116、408），或只圈上半部（131）。可能是標註對範圍的認定，需要醫師確認 |
| **全部 < 0.5，錯法不同** | `malignant (198)`、`benign (223)` | 0.00–0.36 | U-KAN 圈到大片暗區，H-SAM 只圈到一部分 |
| **H-SAM 較好** | `benign (367)`、`benign (236)`、`benign (257)` | U-KAN 0.00–0.32；H-SAM 最高 0.63–0.79 | U-KAN 圈到旁邊的暗區或沒有預測；H-SAM 找到腫瘤，但不同 H-SAM 模型之間差很多（例：367 為 0.00–0.79） |
| **只有 U-KAN seed2981 低分** | `benign (353)`、`benign (315)` | 其他 7 個模型 0.58–0.93 | 偶發：seed2981 多圈了旁邊的區塊 |
| **U-KAN 做得到，H-SAM 做不到** | `malignant (60)` | U-KAN 0.75–0.85；H-SAM 0.08–0.50 | H-SAM 沿著上方邊緣多圈了一長條 |

## 7. 教授的失敗診斷 — [results/diagnostics/](results/diagnostics/)

教授的 [failure_diagnostics.py](https://github.com/OwenWu930302/psi-discussion/blob/main/busi/code/failure_diagnostics.py)（未修改，自我測試 10 項 PASS：[selftest.txt](results/diagnostics/selftest.txt)），作法同 [psi-discussion 第 8 節](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)。
輸入由 [diag_npz_hsam.py](hsam_extension/diag_npz_hsam.py) 產生：測試集 130 張的機率圖（H-SAM 推論，縮到 256×256）、Ψ1 / Ψ6 / Ψ8（baseline 的預測）、梯度；執行：[run_diag_hsam.sh](hsam_extension/run_diag_hsam.sh)。
Ψ 門檻 = 加權清單的最小值（程式用「>」，所以減 1e-7）；Ψ6 為 > 0。

**執行方法**（工作站的 `H-SAM` 資料夾、hsam 環境；約 10 分鐘，不需要訓練）

| 步驟 | 指令 | 做什麼 | 結果 |
|---|---|---|---|
| 1 | `bash run_diag_hsam.sh > run_diag_hsam.log 2>&1` | 自我測試 → base 三部分（梯度用 Ψ8 清單）→ ctrl 與三個專家的失敗類型 → 疊合圖 → 複製到本倉庫 | `results/diagnostics/base_last_psi8_rotation/`、`{ctrl,psi1w3n,psi6w3n,psi8w3n}_last/`、`selftest.txt`、`results/examples/`、`results/analysis/hard_cases_BUSI.csv` |
| 2 | `bash run_align_hsam.sh > run_align_hsam.log 2>&1` | base 的梯度對齊改用 Ψ1、Ψ6 清單 | `results/diagnostics/base_last_psi1_convex/`、`base_last_psi6_cc/` |

兩個腳本都會呼叫：[diag_npz_hsam.py](hsam_extension/diag_npz_hsam.py)（載入 H-SAM，產生教授程式需要的 .npz：機率圖、標註、預測、Ψ、梯度）→ 教授的 `failure_diagnostics.py` → `name_cases.py`（把編號換成影像名稱）。
後兩支在 [psi-discussion/busi/code](https://github.com/OwenWu930302/psi-discussion/tree/main/busi/code)，腳本預設從 `~/桌面/論文/psi-discussion/busi/code` 讀取；那 9 張的清單從 `~/桌面/論文/psi-weighted-ukan/weight_lists/` 讀取。
| 資料夾 | 模型 | 比較什麼 |
|---|---|---|
| `base_last_psi8_rotation/`、`base_last_psi1_convex/`、`base_last_psi6_cc/` | baseline | 三部分都有。失敗類型與 Ψ 偵測三者相同（同一個模型）；梯度對齊分別拿 Ψ8、Ψ1、Ψ6 的加權清單和失敗影像比，回答「加權這份清單能不能幫到 baseline 的失敗」 |
| `ctrl_last/` | 對照組 | 只有失敗類型：專家的比較基準 |
| `psi1w3n_last/`、`psi6w3n_last/`、`psi8w3n_last/` | 三個專家 | 只有失敗類型：和 `ctrl_last` 比，看加權後失敗的種類有沒有改變 |

每個結果資料夾：`summary.json`（整體：失敗類型、recall@k、Ψ 的 AUROC / 門檻、梯度對齊、偵測上限）、`per_case.csv`（每張測試影像一列）。

**7.1 候選區域與失敗類型**（機率 > 0.2 的區塊依最高機率排名，蓋到 ≥ 30% 標註才算命中）

| 模型 | 失敗（Dice < 0.5） | delineation | wrong-choice | missed | recall@1 | recall@5 |
|---|---|---|---|---|---|---|
| base | 12 / 130 | 6 | 0 | 6 | 0.50 | 0.50 |
| ctrl | 14 / 130 | 9 | 1 | 4 | 0.64 | 0.71 |
| psi1w3n | 13 / 130 | 7 | 1 | 5 | 0.54 | 0.62 |
| psi6w3n | 14 / 130 | 7 | 2 | 5 | 0.50 | 0.64 |
| psi8w3n | 13 / 130 | 7 | 2 | 4 | 0.54 | 0.69 |

- baseline 與 U-KAN 一樣沒有 wrong-choice；missed 6 張（U-KAN seed2981 為 9 張）。逐張加權後的模型出現 1–2 張 wrong-choice，看前幾名候選可多救回這幾張。
- baseline 的 6 張 missed：`benign (247)`、`benign (116)`、`malignant (105)`、`malignant (106)`、`malignant (198)`、`benign (408)`，其中前 3 張標註內的最高機率 < 0.06（完全沒當成腫瘤）。

**7.2 Ψ 偵測失敗的能力**（baseline）

| Ψ | AUROC（95% CI） | 抓到的失敗 | 誤報率 | precision | 標記張數 |
|---|---|---|---|---|---|
| Ψ1 凸包比 | —（`benign (116)` 沒有任何預測，Ψ1 無法計算） | 0.75 | 0.27 | 0.22 | 41 |
| Ψ6 連通元件 | 0.71（0.52–0.89） | 0.58 | 0.14 | 0.29 | 24 |
| Ψ8 旋轉一致性 | **0.92（0.84–0.97）** | **1.00** | 0.34 | 0.23 | 52 |

形狀特徵（Ψ1、Ψ6）合起來抓到 83% 的失敗；兩者都沒標到的 85 張中只剩 2 張失敗，在這群裡 Ψ8 的 AUROC 是 0.98。

**7.3 梯度對齊**（baseline；參數 = 兩個 decoder 中產生遮罩的 hypernetwork MLP 最後一層，24,672 維；loss = 最後一個 epoch 的官方 loss）

每個 Ψ 的加權清單各算一次（清單影像權重 × 3；對照 = 從其餘訓練影像隨機抽同樣張數，權重 1）。
結果：[base_last_psi8_rotation/](results/diagnostics/base_last_psi8_rotation/)、[base_last_psi1_convex/](results/diagnostics/base_last_psi1_convex/)、[base_last_psi6_cc/](results/diagnostics/base_last_psi6_cc/)；程式：[run_align_hsam.sh](hsam_extension/run_align_hsam.sh)。

| 加權清單 | 12 張失敗 rho_G | A > 0 | 6 張 missed | 6 張 delineation | 隨機對照 | 118 張非失敗 | 測試集低分 12 張 ctrl → 專家 |
|---|---|---|---|---|---|---|---|
| Ψ8（155 張） | **+0.41** | 11 / 12 | +0.54（6 / 6） | +0.29（5 / 6） | −0.24 | +0.10 | **+0.058** |
| Ψ6（64 張） | **+0.55** | 10 / 12 | +0.77（6 / 6） | +0.33（4 / 6） | −0.33 | +0.03 | +0.005 |
| Ψ1（155 張） | −0.05 | 4 / 12 | −0.20（1 / 6） | +0.09（3 / 6） | +0.06 | +0.09 | +0.020 |

- **Ψ8、Ψ6 的清單與失敗影像同方向**，而且明顯高於隨機對照：這兩個 Ψ 挑到的訓練影像與測試失敗「相關」，missed 6 張全部同方向。
- **Ψ1 的清單與失敗影像無關**（−0.05，與對照相近）：Ψ1（凸包比）挑到的是形狀不規則的影像，和失敗影像需要的方向不同。
- **與 U-KAN 相反**（U-KAN 的 Ψ8 清單：失敗 −0.40、對照 −0.18；[psi-discussion 第 8.3 節](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)）。
- **同方向不代表救得回來**：Ψ6 方向最一致，但清單只有 64 張，低分 12 張只 +0.005；Ψ8 有改善（+0.058），但 `benign (247)`、`benign (116)`、`malignant (105)` 仍是 0，且被 40 張誤挑的正常影像抵銷。這是一階近似，只說明「加一點權重的那一步」往哪裡走。
- 參數與 loss 都和 U-KAN 不同，兩個模型只比較正負，不比較大小。

## 8. 6 種 loss — [loss_BUSI.csv](results/analysis/loss_BUSI.csv)

在 H-SAM 原本的監督 loss（0.1 × CE + 0.9 × Dice，兩個 decoder 依 epoch 加權）上**加一項**或**換一項**，其餘設定與對照組 `ctrl` 完全相同（250 epoch、batch 16、同一個亂數種子），測試集 130 張，last。前三種是特徵 loss（要求預測滿足 Ψ 檢查的性質），後三種是分割 loss（老師指定）。

**8.1 每種 loss 的出處與用法**

| 代號 | loss | 類型 | 論文出處 | 原作者程式 | 對應 Ψ | 在 H-SAM 裡怎麼用 |
|---|---|---|---|---|---|---|
| `tc1` | 旋轉一致性 | 特徵 loss（加一項） | Bortsova et al., *Semi-Supervised Medical Image Segmentation via Learning Consistency under Transformations*, MICCAI 2019（[arXiv 1911.01218](https://arxiv.org/abs/1911.01218)） | 未找到 | Ψ8 | 加 1 × [1 − soft IoU(T(f(x)), f(T(x)))]，T = 旋轉 ±15° |
| `el1` | 彈性變形一致性 | 特徵 loss（加一項） | 同上 | 未找到 | Ψ8 | 同上，T = 論文原本的彈性變形 |
| `star5h` | 星形先驗 | 特徵 loss（加一項） | Mirikharaji & Hamarneh, *Star Shape Prior in Fully Convolutional Networks for Skin Lesion Segmentation*, MICCAI 2018（[arXiv 1806.08437](https://arxiv.org/abs/1806.08437)） | 未找到 | Ψ1 | 加 5 × L_sh（後 125 epoch） |
| `focal` | Focal | 分割 loss（換一項） | Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017（[arXiv 1708.02002](https://arxiv.org/abs/1708.02002)） | [Detectron](https://github.com/facebookresearch/Detectron) | — | CE → Focal（γ = 2） |
| `tversky` | Tversky | 分割 loss（換一項） | Salehi et al., *Tversky loss function for image segmentation using 3D fully convolutional deep networks*, MLMI 2017（[arXiv 1706.05721](https://arxiv.org/abs/1706.05721)） | 未找到 | — | Dice 的腫瘤類 → 1 − Tversky（α = 0.3、β = 0.7） |
| `boundary2` | Boundary | 分割 loss（加一項） | Kervadec et al., *Boundary loss for highly unbalanced segmentation*, MIDL 2019 / MedIA 2021（[arXiv 1812.07032](https://arxiv.org/abs/1812.07032)） | [LIVIAETS/boundary-loss](https://github.com/LIVIAETS/boundary-loss) | — | 加 α × L_B（L_B = 帶號距離 φ × 預測的腫瘤機率） |

**8.2 與論文不同的地方**（修改處標 `[特徵loss-…]` 或 `[loss替換]`；不給對應選項時與原版完全相同）

| loss | 不同處 | 原因 | 程式 |
|---|---|---|---|
| 全部 | H-SAM 有兩個 decoder：加上的 loss 用與監督 loss 相同的比重 (1 − w)·decoder1 + w·decoder2；只改逐張 loss（對照組與 Ψ 專家用的那條路） | 論文的網路只有一個輸出；與對照組相同 | — |
| `tc1`、`el1`、`star5h` | 論文先監督預訓練再微調；這裡 250 epoch 從頭訓練（`star5h` 例外，見下） | 與 H-SAM 官方設定相同 | — |
| `tc1`、`el1` | 只用有標註的訓練影像（= 論文的 SupTC），沒有額外的未標註影像 | BUSI 訓練集都有標註 | [patch_hsam_feat.py](hsam_extension/patch_hsam_feat.py)、[patch_hsam_feat_tc.py](hsam_extension/patch_hsam_feat_tc.py) |
| `tc1`、`el1` | 第一個分支不轉換（就是監督 loss 那次 forward）；論文兩個分支各自隨機轉換 | 監督 loss 保持與對照組相同 | 同上 |
| `tc1` | 轉換用旋轉 ±15°（奇偶 iteration 交替），只算兩邊都在影像內的像素 | 與 Ψ8 相同；論文說明可用其他轉換 | 同上 |
| `el1` | 影像用 bicubic 內插（論文為 spline） | PyTorch 內建 | [patch_hsam_feat_more.py](hsam_extension/patch_hsam_feat_more.py) |
| `tc1`、`el1` | `--accum 4`（論文無） | 兩個分支同時保留計算圖，每份改為 4 張才放得下 16 GB 顯示卡；batch 仍為 16 | 同上 |
| `star5h` | 監督 loss 是 H-SAM 原本的 CE + Dice（論文只有 CE）；L_sh 以像素平均 | 與對照組相同 | 同上 |
| `star5h` | 中心 c = 標註內離邊界最遠的點 | 論文只說由標註自動找 | 同上 |
| `star5h` | 前 125 epoch 只用監督 loss，後 125 epoch 才加 L_sh（論文：先用 CE 訓練 5 epoch 再加） | 從第 0 個 epoch 就加時崩壞（每張都預測為背景，Dice 0），不採用 | [patch_hsam_star_start.py](hsam_extension/patch_hsam_star_start.py) |
| `focal` | α 用 H-SAM 原作者 `utils.Focal_loss` 的預設（背景 0.25、腫瘤 0.75），逐張取像素平均；算出來與原作者的函式相同 | 沿用 H-SAM 原作者 | [patch_hsam_loss.py](hsam_extension/patch_hsam_loss.py) |
| `tversky` | 只有腫瘤類換成 Tversky，背景類維持 Dice，兩類平均（論文只算病灶類） | 保持 H-SAM DiceLoss 的兩類平均結構 | 同上 |
| `boundary2` | 論文的 increase 排程：原本的 loss 權重固定 1，α 從 0.01 起每個 epoch 加 0.01，到 1 為止 | 論文預設的 rebalance 在 α ≈ 0.3（epoch 30）時崩壞（每張都預測為背景，Dice 0），舊模型 `ctrl_boundary` 不採用 | [patch_hsam_boundary2.py](hsam_extension/patch_hsam_boundary2.py) |
| `boundary2` | φ 除以每張影像的 max\|φ\|，縮到 [−1, 1]（**論文沒有**） | 論文以像素為單位，φ 可達 100 以上，α·L_B 遠大於原本的 loss（約 0.5） | 同上 |

訓練腳本：[run_hsam_feat_tc.sh](hsam_extension/run_hsam_feat_tc.sh)（`ctrl_tc1`、`psi8w3n_tc1`）、[run_hsam_feat_other.sh](hsam_extension/run_hsam_feat_other.sh)（`psi1w3n_tc1`、`psi6w3n_tc1`）、[run_hsam_feat_fix.sh](hsam_extension/run_hsam_feat_fix.sh)（`star5h`、`el1`）、[run_hsam_loss.sh](hsam_extension/run_hsam_loss.sh)（`focal`、`tversky`）、[run_hsam_boundary2.sh](hsam_extension/run_hsam_boundary2.sh)（`boundary2`）；比較表：[compare_feat_hsam.py](hsam_extension/compare_feat_hsam.py)；圖：[plot_loss_hsam.py](hsam_extension/plot_loss_hsam.py)（psi_tc_BUSI.png）、[plot_wloss_hsam.py](hsam_extension/plot_wloss_hsam.py)（loss_BUSI.png）。

**8.3 結果**（p = Wilcoxon 配對檢定；低分 12 張 = baseline 測試集 Dice < 0.5 的 12 張，同第 4、5 節）

![loss](results/analysis/loss_BUSI.png)

**圖怎麼讀**：每一列一個模型（含第 9 節的 Ψ8 加權 + Tversky / Boundary）；顏色 = loss 類型（橘 = 沒有加 loss、紫 = 特徵 loss、綠 = 分割 loss），深色 = 對照組、淺色 = Ψ 專家；虛線 = 對照組；* = 與對照組比 p < 0.05。

| 模型 | Ψ 加權 | 加上 / 換掉的 loss | 測試集 Dice | 比對照組 | p | 比只加權 | p | 低分 12 張 | p（比對照組） | Dice < 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| `ctrl`（對照組） | — | — | 0.8280 | — | — | — | — | 0.170 | — | 14 |
| `psi1w3n` | Ψ1 ×3 | — | 0.8246 | −0.0034 | 0.29 | — | — | 0.190 | 0.37 | 13 |
| `psi6w3n` | Ψ6 ×3 | — | 0.8231 | −0.0050 | 0.52 | — | — | 0.175 | 0.88 | 14 |
| `psi8w3n` | Ψ8 ×3 | — | 0.8230 | −0.0051 | 0.047 | — | — | 0.228 | 0.015 | 13 |
| `ctrl_tc1` | — | 旋轉一致性 | 0.8308 | +0.0027 | 0.88 | — | — | 0.191 | 0.26 | 12 |
| `psi1w3n_tc1` | Ψ1 ×3 | 旋轉一致性 | 0.8372 | +0.0092 | 0.35 | **+0.0126** | **0.015** | 0.202 | 0.40 | 11 |
| `psi6w3n_tc1` | Ψ6 ×3 | 旋轉一致性 | 0.8293 | +0.0013 | 0.40 | +0.0062 | 0.11 | 0.207 | 0.26 | 12 |
| **`psi8w3n_tc1`** | Ψ8 ×3 | 旋轉一致性 | **0.8388** | **+0.0107** | 0.18 | **+0.0158** | **0.008** | 0.230 | 0.086 | 10 |
| `ctrl_el1` | — | 彈性變形一致性 | 0.8332 | +0.0052 | 0.20 | — | — | **0.328** | 0.075 | **9** |
| `psi8w3n_el1` | Ψ8 ×3 | 彈性變形一致性 | 0.8345 | +0.0064 | 0.76 | +0.0115 | 0.25 | 0.260 | 0.028 | 11 |
| `ctrl_star5h` | — | 星形先驗 | 0.8184 | **−0.0097** | 0.001 | — | — | 0.221 | 0.038 | 12 |
| `psi1w3n_star5h` | Ψ1 ×3 | 星形先驗 | 0.8153 | **−0.0128** | < 0.001 | −0.0093 | 0.005 | 0.234 | 0.12 | 13 |
| `ctrl_focal` | — | Focal（換 CE） | 0.8211 | −0.0070 | 0.78 | — | — | 0.205 | 0.17 | 14 |
| `ctrl_tversky` | — | Tversky（換 Dice） | 0.8309 | +0.0029 | 0.57 | — | — | 0.236 | 0.086 | 12 |
| `ctrl_boundary2` | — | Boundary | 0.8291 | +0.0011 | 0.65 | — | — | 0.245 | 0.31 | 13 |

- **一致性類（旋轉、彈性變形）最有幫助**：整體都比對照組高（+0.003 到 +0.011，各自不顯著）；困難影像進步最多，彈性變形讓低分 12 張從 0.170 到 0.328，Dice < 0.5 從 14 張減為 9 張。
- **Ψ 加權與旋轉一致性可以疊加**（下圖）：只加權時三種 Ψ 都略低於對照組；加上旋轉一致性後 Ψ1、Ψ8 都比只加權顯著更好（Ψ1 0.8246 → 0.8372，p = 0.015；Ψ8 0.8230 → 0.8388，p = 0.008），Ψ6 較小（+0.006，p = 0.11）。Ψ8 + 旋轉一致性是目前所有 H-SAM 模型中最高的。
- **星形先驗整體顯著變差**：低分影像略升，但其他影像被拉低；BUSI 的惡性腫瘤形狀不規則，要求像星形反而有害。
- **三種分割 loss 影響都很小**：Focal、Tversky、Boundary 與對照組只差 ±0.007，都不顯著；困難影像略升（0.205–0.245），也都不顯著。
- 測試集 Ψ8 中位數（`psi8_test_median` 欄）：對照組 0.043（[psi-discussion 第 10 節](https://github.com/OwenWu930302/psi-discussion/tree/main/busi)的 `gate_simple_BUSI_percase.csv`），旋轉一致性 0.020–0.026（約減半），其他 loss 0.035–0.041：直接要求旋轉一致，Ψ8 降得最多。

![psi_tc](results/analysis/psi_tc_BUSI.png)

**圖怎麼讀**：每組左邊 = 只加權（或對照組），右邊 = 再加上旋轉一致性；上方數字 = 加上旋轉一致性後多了多少與 p（與同一個模型不加旋轉一致性比）；虛線 = 對照組。

## 9. Ψ 加權 × loss — [results/losses/](results/losses/)

回答教授的問題：**Ψ 門檻挑出來的影像（prominent）加權後有沒有變好**。同一種 loss 下，比較有加權和沒加權；第 8 節已有 tc1、el1、star5h 的加權版本，本節新增 Ψ8 加權 + Tversky、Ψ8 加權 + Boundary（設定各自與 `ctrl_tversky`、`ctrl_boundary2` 相同，只差加權；訓練腳本 [run_hsam_wloss.sh](hsam_extension/run_hsam_wloss.sh)）。方法與論文連結整理在 [methods.txt](results/losses/methods.txt)。

**9.1 新增模型**（p = Wilcoxon；比只加權 = 與 `psi8w3n` 比）

| 模型 | Ψ 加權 | loss | 測試集 Dice | 比對照組 | p | 比只加權 | p | 低分 12 張 | Dice < 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| `psi8w3n_tversky` | Ψ8 ×3 | Tversky | 0.8360 | +0.0080 | 0.89 | +0.0131 | 0.63 | 0.194 | 12 |
| `psi8w3n_boundary2` | Ψ8 ×3 | Boundary | 0.8329 | +0.0049 | 0.49 | +0.0100 | 0.96 | 0.273 | 11 |

兩個新模型也畫在第 8.3 節的全部模型一覽圖（`Ψ8 ×3 + Tversky`、`Ψ8 ×3 + Boundary`）。

**9.2 加權是否有效：同一種 loss 下，加權 + loss − 只加 loss** — [summary_BUSI.csv](results/losses/summary_BUSI.csv)

![wloss](results/losses/wloss_BUSI.png)

**圖怎麼讀**：上 = 全部 130 張、中 = prominent、下 = 低分 12 張；每組左 = 只加 loss（最左一組 = 對照組）、右 = Ψ 加權 + 同一個 loss；上方 = 右 − 左與 p（粗體 = p < 0.1）；虛線 = 對照組。

prominent = 測試影像的 baseline Ψ 超過加權清單的門檻（同第 4 節）；括號內為 p 與變好 / 變差張數。

| loss | Ψ | 全部 130 張 | prominent | 低分 12 張 | 加權 + loss |
|---|---|---|---|---|---|
| 旋轉一致性 `tc1` | Ψ8 | +0.008（0.91） | +0.022（52 張，0.62，25 / 24） | +0.039 | **0.8388** |
| 旋轉一致性 `tc1` | Ψ1 | +0.006（0.26） | +0.022（41 張，0.30，23 / 16） | +0.011 | 0.8372 |
| 旋轉一致性 `tc1` | Ψ6 | −0.001（0.98） | −0.032（24 張，0.61，10 / 12） | +0.016 | 0.8293 |
| 彈性變形 `el1` | Ψ8 | +0.001（0.47） | −0.001（0.87，25 / 26） | −0.068 | 0.8345 |
| 星形先驗 `star5h` | Ψ1 | −0.003（0.030） | +0.006（0.081，25 / 15） | +0.013 | 0.8153 |
| Tversky | Ψ8 | +0.005（0.80） | **+0.024（0.067，30 / 19）** | −0.043 | 0.8360 |
| Boundary | Ψ8 | +0.004（0.45） | +0.004（0.52，27 / 22） | +0.029 | 0.8329 |
| 沒有 loss（對照） | Ψ8 | −0.005（0.047） | +0.008（0.66） | +0.058（0.015） | 0.8230 |

- prominent 的影像在大多數 loss 下加權後上升，但沒有一個顯著；Tversky 最接近。
- 沒有 loss 時，加權讓全部影像顯著下降、低分影像顯著上升；加上 loss 後整體不再下降。

**9.3 低分 12 張的前後** — [low_dice_BUSI.csv](results/losses/low_dice_BUSI.csv)（逐張：ctrl → 只加 loss → 加權 + loss；`rescued` = ctrl < 0.5 → ≥ 0.5）

| loss | Ψ | ctrl | 只加 loss | 加權 + loss | 救回張數 |
|---|---|---|---|---|---|
| 旋轉一致性 | Ψ8 | 0.170 | 0.191 | 0.230 | 2 |
| 旋轉一致性 | Ψ1 | 0.170 | 0.191 | 0.202 | 2 |
| 旋轉一致性 | Ψ6 | 0.170 | 0.191 | 0.207 | 1 |
| 彈性變形 | Ψ8 | 0.170 | **0.328** | 0.260 | 2 |
| 星形先驗 | Ψ1 | 0.170 | 0.221 | 0.234 | 2 |
| Tversky | Ψ8 | 0.170 | 0.236 | 0.194 | 0 |
| Boundary | Ψ8 | 0.170 | 0.245 | **0.273** | 3 |

**9.4 梯度檢驗（教授 failure_diagnostics.py）** — [diag_BUSI.csv](results/losses/diag_BUSI.csv)

在每個沒有加權的模型上，比較 Ψ8 加權清單與隨機的其他訓練影像，對該模型自己失敗影像的梯度方向（rho_G > 0 = 加權這份清單會讓失敗影像的 loss 下降）。梯度一律用 H-SAM 原本的 loss（CE + Dice）計算。

| 模型 | 失敗張數 | rho_G（Ψ8 清單） | rho_G（隨機） | A > 0 的失敗比例 |
|---|---|---|---|---|
| `ctrl` | 14 | −0.56 | −0.45 | 7% |
| `ctrl_tc1` | 12 | +0.95 | +0.94 | 100% |
| `ctrl_el1` | 9 | +0.94 | +0.93 | 100% |
| `ctrl_tversky` | 12 | +0.90 | +0.90 | 100% |
| `ctrl_star5h` | 12 | +0.09 | +0.10 | 58% |
| `ctrl_focal` | 14 | −0.75 | −0.71 | 0% |
| `ctrl_boundary2` | 13 | −0.30 | +0.08 | 8% |

- 每個模型上 Ψ8 清單和隨機清單幾乎一樣：加權的方向由 loss 決定，不是由清單決定；與 9.2 加權效果都很小一致。

**9.5 困難樣本** — [hard_cases_BUSI.csv](results/losses/hard_cases_BUSI.csv)：baseline 或 ctrl 的 Dice < 0.5 共 14 張，全部是 Ψ8 prominent；其中 6 張（`benign (247)`、`benign (116)`、`malignant (106)`、`benign (299)`、`malignant (116)`、`benign (131)`）在第 8、9 節的 18 個模型都 < 0.5。每種 loss 的 130 張完整逐張表：`<loss>_BUSI_percase.csv`（欄位見 [loss_tables_hsam.py](hsam_extension/loss_tables_hsam.py) 開頭）。

## 資料夾

| 路徑 | 內容 |
|---|---|
| [hsam_extension/](hsam_extension/) | 資料轉換、兩個 patch、預測與 Ψ、篩選、記憶體測試、訓練腳本、整理（collect_hsam.py）、分析（analyze_hsam.py）、失敗診斷（diag_npz_hsam.py、run_diag_hsam.sh）、疊合圖（overlay_hsam_ukan.py）、U-KAN 對照（compare_ukan_hsam.py）、Ψ1 / Ψ6 清單的梯度對齊（run_align_hsam.sh）、特徵 loss（patch_hsam_feat*.py、patch_hsam_star_start.py、run_hsam_feat_*.sh、compare_feat_hsam.py）、分割 loss（patch_hsam_loss.py、patch_hsam_boundary2.py、run_hsam_loss.sh、run_hsam_boundary2.sh）、第 8 節的圖（plot_loss_hsam.py）、第 9 節（run_hsam_wloss.sh、run_diag_feat_hsam.sh、loss_tables_hsam.py、loss_methods.txt、圖 plot_wloss_hsam.py） |
| [results/percase/](results/percase/) | 每個模型逐張結果（訓練集 + 測試集）：`dice`（原始解析度）、`dice256`、Ψ1–Ψ10（base 才有 Ψ） |
| [results/training_logs/](results/training_logs/) | 官方 trainer 的逐迭代紀錄（`_log.txt`）與設定（`_config.txt`） |
| [results/analysis/](results/analysis/) | 上面各節的表格與圖；檔名、欄位與 psi-weighted-ukan 的 `results/analysis/` 相同（`checkpoint` 皆為 last）；`hard_cases_BUSI.csv` 為第 6 節；`compare_UKAN_HSAM_BUSI.*` 為第 1 節的 U-KAN 對照；`loss_BUSI.*`、`psi_tc_BUSI.png` 為第 8 節 |
| [results/losses/](results/losses/) | 第 9 節：方法與論文（`methods.txt`）、每種 loss 的逐張表（`<loss>_BUSI_percase.csv`）、彙整（`summary_BUSI.csv`）、低分前後（`low_dice_BUSI.csv`）、困難樣本（`hard_cases_BUSI.csv`）、失敗診斷與梯度檢驗（`diag_BUSI.csv`）、圖（`wloss_BUSI.png`） |
| [results/examples/](results/examples/) | 第 6 節的疊合圖：`low_dice_overview.jpg`（一覽）、`low_dice/`（每張影像 8 個模型） |
| [results/diagnostics/](results/diagnostics/) | 第 7 節：每個模型的 `per_case.csv`、`summary.json`（教授程式的輸出；`base_last_psi8_rotation`、`base_last_psi1_convex`、`base_last_psi6_cc` = baseline，梯度對齊分別用 Ψ8、Ψ1、Ψ6 清單；`ctrl_last` 與 `psi*w3n_last` = 對照組與專家的失敗類型），`selftest.txt` |
| [weight_lists/](weight_lists/) | Ψ 篩選結果（`proxy_selection_busi.csv`）與三份加權清單 |

## 重現

```
git clone https://github.com/Cccccczh404/H-SAM.git && cd H-SAM && git checkout 5bdf491
# 放入 hsam_extension/ 的檔案，下載 SAM ViT-B 權重到 checkpoints/
python patch_hsam_weighted.py && python patch_hsam_accum.py
python prep_busi_hsam.py <U-KAN inputs/busi> ../data/busi
nohup bash run_hsam_busi.sh > run_hsam_busi.log 2>&1 &          # 5 個模型，RTX 4080 約 15 小時
python collect_hsam.py --base .. --repo <本倉庫> --masks <inputs/busi/masks/0>
python hsam_extension/analyze_hsam.py --ukan_repo ../psi-weighted-ukan   # 在本倉庫根目錄
bash run_diag_hsam.sh > run_diag_hsam.log 2>&1   # H-SAM 資料夾：失敗診斷 + 疊合圖（需 psi-discussion 的 failure_diagnostics.py、name_cases.py）
# 第 8 節 6 種 loss（H-SAM 資料夾）
python patch_hsam_feat.py && python patch_hsam_feat_tc.py && python patch_hsam_feat_more.py && python patch_hsam_star_start.py
python patch_hsam_loss.py && python patch_hsam_boundary2.py
nohup bash run_hsam_feat_tc.sh > run_hsam_feat_tc.log 2>&1 &         # ctrl_tc1、psi8w3n_tc1
nohup bash run_hsam_feat_other.sh > run_hsam_feat_other.log 2>&1 &   # psi1w3n_tc1、psi6w3n_tc1
nohup bash run_hsam_feat_fix.sh > run_hsam_feat_fix.log 2>&1 &       # ctrl_star5h、psi1w3n_star5h、ctrl_el1、psi8w3n_el1
nohup bash run_hsam_loss.sh > run_hsam_loss.log 2>&1 &               # ctrl_focal、ctrl_tversky（boundary 舊版崩壞）
nohup bash run_hsam_boundary2.sh > run_hsam_boundary2.log 2>&1 &     # ctrl_boundary2
python collect_hsam.py --base .. --repo <本倉庫> --masks <inputs/busi/masks/0> --models ctrl_tc1 psi8w3n_tc1 psi1w3n_tc1 psi6w3n_tc1 ctrl_el1 psi8w3n_el1 ctrl_star5h psi1w3n_star5h ctrl_focal ctrl_tversky ctrl_boundary2
python compare_feat_hsam.py --out ../outputs --tag tc1 tc1:psi1w3n tc1:psi6w3n el1 star5h:psi1w3n focal tversky boundary2 --repo <本倉庫>   # → loss_BUSI.csv
python hsam_extension/plot_loss_hsam.py      # 第 8 節 psi_tc_BUSI.png（本倉庫根目錄）
# 第 9 節（H-SAM 資料夾）
nohup bash run_hsam_wloss.sh > run_hsam_wloss.log 2>&1 &             # psi8w3n_tversky、psi8w3n_boundary2
nohup bash run_diag_feat_hsam.sh > run_diag_feat_hsam.log 2>&1 &     # 失敗診斷 + 梯度檢驗 + results/losses/
python hsam_extension/plot_wloss_hsam.py     # loss_BUSI.png（第 8、9 節全部模型）與 wloss_BUSI.png（本倉庫根目錄）
```

環境：Python 3.10、torch 2.2.0 + cu118、官方 requirements（不含 mmcv 等未使用的套件）。
