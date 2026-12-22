# 浮點字形配準

## 在 lab-dgx 上測試新圖

把新圖放在本目錄的 targets 下，每個子資料夾用四個小寫字母命名，例如 targets/abcd/image_1_1.png。圖檔名稱不限，數量不必剛好十張。必須是 120×100、藍底白字的 PNG，請先解壓縮。已知資料夾名會決定字母和順序。原先的 40 張另外放在 reference40，不會混入新圖。

在這個資料夾開啟 VS Code 終端機執行以下命令。第一行跑兩個模型，第二行只跑四參數，擇一即可。

```bash
bash run.sh
bash run.sh --model 4
```

如果終端機位於上兩層的專案根目錄，執行 bash run_targets.sh 即可。啟動器會自動使用專案中的 work/env 與 GPU。若已經有自己的圖片根目錄，可直接指定，無須複製。

```bash
bash run.sh --input /your/path/to/targets --model both
bash run.sh --input reference40
```

每次執行都會建立 results/時間戳記/，終端機最後一行會顯示完整路徑。可用 --out 指定尚不存在的輸出目錄。預設 --batch 256，依序跨資料夾合併，顯存不足可降至 64、32 或更低。4× 精修每次最多 64 張，8× 輸出最多 8 張，最後一批不用補齊。重跑會處理輸入目錄內全部符合格式的圖片。不要把結果資料夾放入四字母子目錄。移到別台機器時，先在 Python 3.12 環境安裝對應硬體的 PyTorch 及 requirements.txt，再執行 python run.py。

## 批次與低分重試

現在不需要手動合併資料夾。從專案根目錄可直接跑：

```bash
bash run_targets.sh --batch 256 --model 4
bash run_targets.sh --batch 256 --model both
```

預設 --init auto。依照 Spicy Rice 的字寬估算起始字級和位置，以 (10,68) 為首字基線起點，位移允許 ±30 px，對數縮放允許 ±0.48。若前景 IoU 低於 99%，只對該圖再跑一次 --init wide，保留兩次中 IoU 較高的結果。scores.csv 內的 init_4、init_5 記錄選用的起點。此策略適合已知目標圖的逐圖重建，評分也是選解依據，不能當成獨立預測準確率。

--init layout 使用同樣的字寬起點但不重試。--init wide 以文字框置中並放寬範圍。--init center 沿用舊版置中起點及 ±20 px、±0.24 的範圍。所有模式都使用跨資料夾批次，批次大小與 CUDA 數值誤差可能影響最佳化落點。若要維持原本的參數限制做對照，可用 --init center。

## 讀取結果

- summary.csv 依資料夾和模型列出平均、中位數、最低、最高 IoU 及達到 99% 的張數。ALL 是所有影像的算術平均。dof 是每字參數數量。
- scores.csv 每張一行。IoU_4 與 IoU_5 使用 0–1，gain_5_minus_4_pp 為五參數減四參數的百分點差。MSE 比較連續 alpha。
- 4d/ 和 5d/ 下有重建 PNG、每字的參數與從 source 映到 target 的 3×3 矩陣 JSON。原點在左上角，角度為弧度，順時針為正。tx、ty 單位為像素。log_scale 是對數尺度，第五項 half_log_aspect 是兩軸倍率比值的對數除以二。

## 40 張原圖上的對照

| 版本 | 四參數平均 IoU | 五參數平均 IoU |
|---|---:|---:|
| 舊版 Pillow 整數字框 | 98.3075% | 99.6462% |
| 新版輪廓，刻意只將字寬高取整 | 98.7439% | 99.6135% |
| 新版輪廓，浮點尺寸 | 99.6707% | 99.6597% |

原圖結果保存在 results/original40。四參數 22 張較高、4 張持平、14 張較低。這批圖只含 13 個不同字母。四參數和五參數都能逐張超過 99%，無法據此判定未見字形或其他形變的最佳選擇。兩組都以影像作為配準目標，不使用參數標籤或 CNN。

renderer.py 以 FontTools 讀取原始輪廓，用同一浮點倍率縮放兩軸，保留次像素中心、基線與偏移。o、n、x 以墨跡高度 30 px 定標，其他字母用 50 px/em。中心 x 為 28、49、70、91，基線 y=64。使用 12× 字形紋理及浮點逆映射，初始圖層以 8× 取樣。多尺度 120 步、原尺寸 160 步、4× 精修 100 步，最後以每軸 8× 面積取樣並輸出 8-bit PNG。離散像素網格與最終顏色量化仍保留。前景定義為紅色通道 > 128。

results/rounded_control 使用相同流程，僅在輪廓配置時把兩軸尺寸各自取整，錨點維持相同。可用 python rounding_control.py --input reference40 重做。舊版還使用了不同的光柵化與對齊方式，因此舊版到新版的全部差距不能只歸因於取整。執行 python verify.py 可核對封存的兩輪共 160 張輸出、矩陣及矮字高度。GPU 浮點運算可能導致些微差異。

## 自行生成四字母圖片

在專案根目錄使用 `bash generate_targets.sh abcd baxo --count 10 --seed 42`。每組字串須為四個小寫英文字母。省略 seed 時每次重新抽樣。輸出在 generated 下的新時間戳資料夾，包含各字串的 PNG 和記錄每張字級、順時針角度、座標的 samples.jsonl。可用 --out 指定尚不存在的輸出目錄。需要 libgd、Pillow、NumPy 和專案內的 Spicy Rice 字型，不需要 GPU 或真實圖片。

以 libgd 測量整串 30 pt、0 度的 bbox[2] 減 bbox[0] 得 W。七個候選值為 floor(92.8 × n / (W − 6))，n 從 26 到 32。每個字母獨立均勻抽一個候選和 −10 到 10 的整數角度。此經驗公式符合 99 組既有字串。超出實測範圍的字串可能出現重複字級或裁切。生成器保留重複的抽樣位置，並維持原畫布及基線。執行 verify_sizes.py 可比對原始字級統計。

## 瀏覽器 Demo

在專案根目錄執行 `bash demo.sh`，在 VS Code 的「連接埠」轉送 8765，開啟 http://127.0.0.1:8765/ 。可用 `bash demo.sh --port 8766` 更換埠號。僅監聽本機，按 Ctrl+C 停止。輸入四個英文字母後按 Enter 即可重新抽取八張圖，或按「隨機四字母」換字串。點選「複製 PNG」可將 120×100 原圖複製到剪貼簿。

## PyTorch 動態 OCR 資料

在專案根目錄執行 `bash ocr_data.sh --size 30000 --batch 128 --workers 8` 量測純 CPU 資料產生與載入速度。這項測試不會訓練模型或寫入圖片。以下範例從專案根目錄匯入。

```python
from torch.utils.data import DataLoader
from outputs.glyphfit.ocr_data import OCRDataset

train = OCRDataset(size=1_000_000, split="train", seed=42)
val = OCRDataset(size=10_000, split="val", seed=42)
loader = DataLoader(train, batch_size=128, num_workers=8,
                    persistent_workers=True, pin_memory=True)
for epoch in range(10):
    train.set_epoch(epoch)
    for images, labels in loader:
        images = images.to("cuda", non_blocking=True).float().div_(255)
        labels = labels.to("cuda", non_blocking=True)
        # 在這裡執行訓練步驟
```

每個樣本包含 RGB uint8 [3,100,120] 與 int64 [4]，依序以 a=0 到 z=25 編碼。上例在 GPU 轉浮點並縮放至 [0,1]。CPU 訓練時把裝置改為 cpu，關閉 pin_memory 即可。若在使用 spawn 的環境啟動多個 worker，請將建構 loader 和迴圈放入 main 函式並以 __main__ 防護。

訓練與驗證分別從 411,279 與 45,697 種不重疊的字串中有放回抽樣，size 指每輪圖片數。每輪開始前設定 set_epoch，讓相同索引得到新樣本。驗證集忽略 epoch。相同 seed、split、epoch、索引可重現，不受 worker 數量影響。不需要 shuffle，資料索引本身已對應隨機字串。極端字寬可能使圖形超出畫布，標籤仍為原始四個字母。
