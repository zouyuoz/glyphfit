# CNN + CTC 100k

下載 [custom.onnx](custom.onnx)（3,828,667 bytes）及 [charsets.json](charsets.json)。[整合方式](../../README.md)

[純卷積網路](../../../train_ctc.py) 以 CTC loss 訓練 100,000 步，不含 RNN。匯出圖輸出 30 個時間步的類別 ID。固定合成驗證集 10,000 張全部整串正確，匯出的 ONNX 亦已重測。這個 100% 僅適用於該驗證集，驗證集曾用於選擇權重。

安裝首頁列出的驗證環境與 libgd 後，從 repo 根目錄執行以下指令。第一行核對 ddddocr 與 ONNX Runtime，第二行重建固定驗證集並計算整串準確率。

```bash
bash verify_ctc.sh outputs/glyphfit/models/ctc/ctc100k
work/ctc311/bin/python outputs/glyphfit/validate_ctc100k.py
```
