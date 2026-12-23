# Query-XS 300k

下載 [custom.onnx](custom.onnx)（486,236 bytes）及 [charsets.json](charsets.json)。[整合方式](../../../README.md)

119,626 個參數。使用四個固定位置分類，匯出時插入 blank，輸出 `[c1, 0, c2, 0, c3, 0, c4]`，可由 ddddocr 直接解碼。訓練使用分類與蒸餾損失。架構見 [tiny_models.py](../../../../tiny_models.py)，匯出見 [train_tiny.py](../../../../train_tiny.py)。

在 [Query 300k 同批測試](../../../../../../reports/query300k/results.csv) 中為表現最佳的單模型。固定種子 728613059，45,691 組保留字串，100 萬張合成圖錯 1 張，整串正確率 99.9999%。這是該次測試的實測結果，無法保證新資料也有相同表現。

從 repo 根目錄執行相容性檢查。

```bash
bash verify_ctc.sh outputs/glyphfit/models/tiny/query300k/query-xs
```
