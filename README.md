# GlyphFit

產生 120 × 100 的四字母圖片，並用 ddddocr 載入自訂 ONNX 辨識。若只想接入現有程式，建議先用 **Query-XS**。

| 要找的內容 | 入口 | 驗證結果 |
|---|---|---|
| Target 生成器 | [使用說明](outputs/glyphfit/GENERATOR.md) · [generate.py](outputs/glyphfit/generate.py) | 99 組字串、1,871 張原圖用還原參數重繪，RGB 逐像素一致 |
| 純 CNN + CTC | [ctc100k 模型與字元表](outputs/glyphfit/models/ctc/ctc100k/) | 固定合成驗證集 10,000 / 10,000，整串正確率 100% |
| 百萬張比較中最佳單模型 | [Query-XS 模型與字元表](outputs/glyphfit/models/tiny/query300k/query-xs/) | 獨立合成測試集 999,999 / 1,000,000，整串正確率 99.9999% |

兩個數字的資料集大小與用途不同，不能直接排名。詳見 [Query 系列比較](reports/query300k/results.csv)。

## 快速使用

在模型目錄中一起下載 **custom.onnx** 和 **charsets.json**，不同模型請分開存放。使用原始 PNG，直接交給 ddddocr 做灰階與正規化。詳見 [輸入輸出與整合範例](outputs/glyphfit/models/README.md)。

以下指令從 repo 根目錄執行。使用 Python 3.11 與 CPU 版本的 ONNX Runtime。

```bash
python3.11 -m venv work/ctc311
work/ctc311/bin/python -m pip install -r outputs/glyphfit/requirements-ctc-cpu.txt
sample=outputs/glyphfit/models/tiny/query300k/query-xs/probe0.png
work/ctc311/bin/python outputs/glyphfit/read_target.py "$sample" --model xs
work/ctc311/bin/python outputs/glyphfit/read_target.py "$sample" --model ctc
```

兩次都應印出 `baxo`。只做模型推論不需安裝系統 libgd。

## 研究與訓練


- [字形配準與實驗紀錄](outputs/glyphfit/README.md) 使用 Spicy Rice 與 libgd。字型授權見 [OFL](outputs/glyphfit/assets/OFL.txt)。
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

F2 可用 `--batch` 指定任意正整數，預設 64。每 64 張有 48 張一般圖與 16 張困難圖，餘數跨批次輪替。batch 32 時每批有 24 張一般圖與 8 張困難圖。模型選項有 xs、56、xx、40、nano，xx 對應 query-xxs。以下為支援 BF16 的 CUDA 環境短測指令，輸出目錄需尚未建立。

```bash
bash train_f2.sh --model nano --fast --distill --steps 4 --online-every 2 --out outputs/glyphfit/models/hard/local_smoke
```

## 快照範圍

收錄研究程式、分析報告、蒸餾教師與主要 Query 模型。原始圖片、外部模型、本機環境、完整訓練紀錄、續跑檢查點與大型測試快取留在本機。部分歷史分析需另行產生快取，部分歷史設定含原機器路徑。
