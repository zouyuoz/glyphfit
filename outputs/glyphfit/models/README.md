# ddddocr 自訂模型

建議先下載 [Query-XS](tiny/query300k/query-xs/)，如需使用 CTC loss 訓練的模型，請選 [CNN + CTC](ctc/ctc100k/)。各自取同一目錄的 custom.onnx 和 charsets.json 即可，無需 PyTorch。

```python
from pathlib import Path
import ddddocr

folder = Path("outputs/glyphfit/models/tiny/query300k/query-xs")
reader = ddddocr.DdddOcr(
    show_ad=False,
    import_onnx_path=str(folder / "custom.onnx"),
    charsets_path=str(folder / "charsets.json"),
)
print(reader.classification((folder / "probe0.png").read_bytes()))  # baxo
```

範例從 repo 根目錄執行。自行下載兩個檔案時，將 folder 改為模型目錄，probe0.png 改為自己的 PNG 路徑。參考 [命令列版](../read_target.py)。

## 介面

- ddddocr 1.5.6、onnxruntime 1.23.1 CPU、Python 3.11。
- PNG 不裁切，使用 LANCZOS 縮放到寬 120、高 100，轉 Pillow L 灰階。正規化為 `(gray / 255.0 - 0.456) / 0.224`。呼叫 classification 時由套件完成，避免重複前處理。
- ONNX 輸入 `input1`，float32，形狀 `[N, 1, 100, 120]`。輸出 `output` 為 int64 字元 ID，CTC 為 30 個時間步，Query-XS 為 7 個位置。
- 字元表 index 0 是 blank，以空格佔位。1 至 26 對應 a 至 z。使用 CTC greedy decode，合併連續相同 ID 並去掉 blank。兩模型皆支援重複字母。
- [舊版紅色通道模型](LEGACY.md) 的輸入規格僅適用於早期實驗。

[回專案首頁](../../../README.md)
