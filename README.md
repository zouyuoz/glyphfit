# GlyphFit

四字母合成影像、幾何擬合與輕量 OCR 的研究專案。主要程式位於 [outputs/glyphfit](outputs/glyphfit/README.md)。

## 專案入口

- [樣本生成與 Demo](outputs/glyphfit/generate.py) 使用 Spicy Rice 與 libgd。字型授權見 [OFL](outputs/glyphfit/assets/OFL.txt)。
- [CTC 與 ONNX](outputs/glyphfit/CTC.md) 說明模型匯出和推論驗證。
- [Query 300k 測試](reports/query300k/results.csv) 與 [收斂曲線](reports/query300k/comparison.png) 比較五種尺寸。
- [困難樣本分析](reports/f-audit/README.md) 說明 F2 的取樣依據。

## 執行

從專案根目錄操作。訓練腳本使用 work/env，ONNX 驗證使用 work/ctc311。請先安裝系統的 libgd，並依 GPU 環境選用相容的 PyTorch。

```bash
python3 -m venv work/env
work/env/bin/python -m pip install -r outputs/glyphfit/requirements.txt onnx onnxscript
python3.11 -m venv work/ctc311
work/ctc311/bin/python -m pip install -r outputs/glyphfit/requirements-ctc-cpu.txt
bash train_f2.sh --help
```

F2 使用 64 張一批，其中 48 張為一般圖片。模型選項有 xs、56、xx、40、nano，xx 對應 query-xxs。以下為支援 BF16 的 CUDA 環境短測指令，輸出目錄需尚未建立。

```bash
bash train_f2.sh --model nano --fast --distill --steps 4 --online-every 2 --out outputs/glyphfit/models/hard/local_smoke
```

## 快照範圍

收錄研究程式、分析報告、蒸餾教師與主要 Query 模型。初次提交時 F2 500k 仍在訓練，該目錄僅代表當時進度。原始圖片、外部模型、本機環境、完整訓練紀錄、續跑檢查點與大型測試快取留在本機。部分歷史分析需另行產生快取，部分歷史設定含原機器路徑。
