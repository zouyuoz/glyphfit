# 四字母 OCR CPU 模型

## 推論

使用 Python 3.11。在模型所在的部署包解壓目錄執行

```bash
python -m pip install -r requirements-cpu.txt
python predict.py model.onnx example.png
```

在 lab-dgx 專案根目錄可以直接執行

```bash
cd outputs/glyphfit
../../work/ort311/bin/python predict.py models/small_pruned/model.onnx size_study/examples/baxo/img_0001.png
```

推論僅需 ONNX Runtime CPU、NumPy、Pillow。輸入須為 120 × 100 的指定藍底白字圖片。程式將紅色通道轉換為 (R − 2) / 253，ONNX 接收名稱 image、float32、形狀 [N,1,100,120] 的資料。輸出 logits 的形狀為 [N,4,26]，最後一維取 argmax，依序將 0 至 25 解為 a 到 z。模型固定輸出四個字母，沒有空字元、拒判或信心校準。

## 實驗

Small 的四個卷積區塊分別有 32、64、128、192 個通道，Medium 為 48、96、192、288。每個區塊使用兩層 3×3 卷積、BatchNorm 和 ReLU。最後垂直平均池化，保留 15 個水平位置，使用線性層輸出 104 個 logits。

兩個基準模型各使用 409,600 個動態樣本。small_pruned 從 Medium 依 BatchNorm 縮放量及保留的輸入權重能量選擇通道，實際移除三分之一的通道後，以 614,400 個額外樣本微調。small_extended 從 Small 繼續訓練 819,200 個樣本。使用固定 10,000 張驗證集選擇整串正確率最高的 checkpoint。同分取較晚版本。INT8 為 QDQ 靜態量化，以 256 張合成訓練圖片校準。

訓練、驗證、測試字串分別為 365,498、45,688、45,691 組，互不重疊。測試圖片在測試字串中有放回抽樣。99 組真實圖片的字串均已從這三個集合排除，但生成公式曾參考相同真實資料。若 targets 資料夾改變，重新訓練時分割也會改變。各模型的 config.json 保留本次排除清單。標準 10,000 張 CPU 測試與 100,000 張 GPU 測試使用不同亂數種子，兩者共用測試字串池。

模型子目錄中的 model.onnx 是 FP32 版本，int8.onnx 為量化版。`*.real.csv` 和 `*.synthetic.csv` 只列出錯誤。`*.metrics.json` 記錄 CPU 準確率和初測時間。比較速度請使用訓練完成後單獨執行的 latency.csv，單張預熱 50 次後計時 500 次，不含讀圖和前處理。gpu100k.csv 為 PyTorch FP32 批次測試。

在乾淨專案副本使用 bash train_compare.sh 可重跑實驗，須提供 CUDA、PyTorch、libgd、字型與兩個 Python 環境。腳本會保護已有的模型目錄。部署不需要這些訓練依賴。

ensemble 將 small_extended 和 small_pruned 的輸出 logits 取算術平均。部署包為單檔模型，內部含兩個分支。metrics.json 的 max_error 指與 PyTorch 在 32 個輸入上的最大 logits 絕對差，matched_of_32 指這 32 例整串預測一致的筆數。此比較與真實標籤準確率分開計算。

cpu100k.csv 使用另外一批 100,000 張新抽樣圖片，直接測試兩個 INT8 ONNX。此表的 ensemble 欄為兩個 INT8 推論結果的 logits 平均，未另執行合併圖。由 verify_int8.py 產生，可用 cpu100k_errors.csv 的 index 重建失敗樣本。這些合成測試均使用專案字型和生成規則，無法代表其他字型或來源。
