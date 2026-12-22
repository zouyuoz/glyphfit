# 純 CNN + CTC，ddddocr 1.5.6

以下指令在專案根目錄執行。train_ctc.sh 使用 work/env 的 GPU PyTorch 和 ONNX；verify_ctc.sh 使用已建立的 work/ctc311（Python 3.11，套件見 requirements-ctc-cpu.txt）。沿用 generate.py、split_ocr.py、gd_spacing.py、Spicy Rice 和 libgd。驗證不依賴 CUDA。每次 --out 指定新資料夾，不指定會建立時間戳資料夾。

```bash
run=outputs/glyphfit/models/ctc/demo01
bash train_ctc.sh --out "$run" --steps 5 --batch 32 --height 100 --width 120
bash verify_ctc.sh "$run"
bash verify_ctc.sh "$run" outputs/glyphfit/size_study/examples/baxo/img_0001.png
bash train_ctc.sh --export-only "$run"
```

動態寬度使用 --width -1 --height 64。圖片先以 Lanczos 縮放至 int(原寬 × (H / 原高)) × H，再轉灰階。固定寬時直接縮放到 W × H。兩者都使用 (L / 255 - 0.456) / 0.224。輸入為 float32 [N,1,H,W]。模型使用 8 層 Conv2d、池化、高度平均、2 層 Conv1d，時間步 T=floor(W/4)。沒有循環層。動態寬不代表訓練資料本身會有多種比例，現有生成器固定產生 120×100；若擴充異尺寸資料，須按寬度分批或 padding 並傳入各自的有效長度。

訓練輸出 [N,T,27]，對類別做 log_softmax 後轉為 [T,N,27] 送入 CTC Loss。標籤 a 至 z 用 1 至 26，0 保留給 blank。四個相同字母需至少七步，因此訓練資料縮放後寬度至少 28。CTC 驗證計算完整字串正確率。在各 --val-every 步與最後一步儲存 last.pt，最佳 val_exact 儲存為 best.pt，同分取較晚者。--init PATH 只載入此架構的權重，重新建立 optimizer 和 scheduler。--steps 為實際更新次數，總樣本數為 steps × batch。--lr 是 AdamW 的初始學習率，使用 cosine 衰減。其餘選項用 bash train_ctc.sh --help。

ONNX opset 17，使用 torch.onnx.export 的 dynamo=False 路徑。輸入名 input1、輸出名 output，batch 動態；動態寬時另指定 input1 軸 3 與 output 軸 1。ONNX 內部 ArgMax 產生 int64 [N,T]。charsets.json 的 image 順序是 [W,H]，channel=1、word=false；charset[0] 是空白占位符，不輸出空白。相鄰重複的 ID 合併後捨去 0，例如 [1,1,0,1,2] 讀為 aab。ddddocr.classification 每次讀一張。

只需部署 custom.onnx 和 charsets.json。以下使用 Python 3.11 及 ddddocr 1.5.6。

```python
from pathlib import Path
import ddddocr
run = Path("outputs/glyphfit/models/ctc/demo01")
reader = ddddocr.DdddOcr(show_ad=False, import_onnx_path=str(run/"custom.onnx"),
                         charsets_path=str(run/"charsets.json"))
print(reader.classification((run/"probe0.png").read_bytes()))
```

驗證程式需要保留 probe*.png、probe*.npz，會以實際 ddddocr 的 session 檢查前處理與 ID，再從記憶體中的 ONNX 副本讀出 ArgMax 前的 logits 比對 PyTorch。另用人工 ID 測試連續重複字解碼。短測權重僅供介面驗證，未收斂。

### 即時進度

progress.jsonl 只在驗證完成後追加一行，包含 step、loss、lr、seconds 和 val_exact。--val-every 控制驗證頻率，最後一步也會驗證。舊指令中的 --log-every 不影響寫入頻率。

### CUDA 加速選項

支援 BF16 的 CUDA 裝置可以加上 `--fast`，啟用 BF16 autocast、channels-last 二維特徵和 fused AdamW。CTC 的 log_softmax、loss、驗證與 ONNX 匯出仍用 FP32。這會改變訓練的浮點數值，並不保證相同的收斂軌跡。已啟動的行程不受影響。若另開實驗以 --init 匯入 last.pt，僅會載入模型權重，學習率排程、優化器和資料索引會重新起算。
