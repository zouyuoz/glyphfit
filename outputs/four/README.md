# 四字母投影與外觀重建

在本目錄使用 Python 3.12，需 PyTorch、NumPy、Pillow 與系統字型 DejaVu Sans（圖表標題）。Spicy Rice Regular 和 OFL 隨附。CUDA 可用時自動啟用。上一輪 128×128 的實驗保留在另一個目錄。

## 直接使用

```bash
python fit.py baxo baxo/Target.png --out new_fit --steps 30
```

輸入四個已知小寫字母和同色系 RGB 圖。高度必須是 100，寬度至少 100。超寬時依白字邊界水平置中擷取 100 欄，若文字本身超寬會裁字。附件原尺寸 120×100，本次擷取 x=2…101，沒有縮放。以紅通道 (R−2)/253 還原 alpha。輸出 fit.json 中 H_pixels 是四個從原圖映至裁後目標圖的 3×3 矩陣，左上為 (0,0)，x 向右、y 向下，列向量左乘。回到原附件座標時，投影後 x 再加 left。z 為歸一化局部參數。遮擋時矩陣沒有唯一性。示例只檢驗外觀。

## 樣本

每次均勻抽四字，可重複。四張 100×100 alpha 圖依字序排列，字形墨跡水平中心約為 x=18、39、60、81，基線 y=64。以 Spicy Rice 400 px 渲染後約縮小八倍，o、n、x 的墨跡高度固定 30 px，b 高 39 px，保留升降部。寬字可重疊，變形後可裁邊。白色 #FFFFFF，背景 #026DDF。

每字以 (中心 x,49.5) 為原點，20 px 為單位。z 各維均勻抽 ±1，依序乘上 ±5 px、±5 px、±0.26 rad、±0.12、±0.08、±0.13、±0.065、±0.065 的半寬，分別對應平移、旋轉、對數尺度、半對數長寬比、水平剪切及兩個透視量。H = T R S K P。圖層各自逆向雙線性取樣後，合成 alpha 為 1−∏(1−αᵢ)。這只適用於本例同色字。圖層不可先合併再分別變形。

## 實驗

CNN 輸入四個 source 圖層與一個 target 合成圖，共五通道。輸出 4×8，經 1.25 tanh 限幅。三種訓練各用種子 17、29、41，每次 800 步，每步 64 組。AdamW 學習率從 0.001 餘弦衰減到 0.0001。pixel 使用合成 alpha MSE，dice 使用 Σ(a−b)² / (Σa²+Σb²+ε)，layers 再加 0.5 倍逐字平均 Dice loss。無參數監督。推論時僅有合成目標。額外優化固定模型，以 Adam、學習率 0.055 調整 32 個輸出原值 30 步，每張保留最低合成 MSE。identity_refine 使用相同優化器，從零變換開始。

固定測試集種子 802，共 1,024 組。IoU 對 alpha > 0.5 的前景計算交並比。BF1 對二值內輪廓以 3×3 鄰域匹配。MSE 使用整幅連續 alpha。IoU_P05 為每次測試的低端第五百分位，再跨種子平均。重疊比例為至少兩層覆蓋面積除以合成前景面積，none、0–10%、≥10% 三組分別有 50、744、230 張。不同組字形與變換分布不同。固定字型、字距及有限變形下的分數不能直接外推到其他排版、嚴重遮擋或相機影像。

## 重跑

```bash
python pilot.py
python refine.py
python baseline.py
python summary.py
python show.py
```

已有 .pt 時會載入。從頭訓練請複製 Python 程式與 assets 到空目錄執行。GPU 浮點運算可能造成小幅差異。scores.csv、refined.csv、baseline.csv 保留個別分數。examples.png 和 layers.png 是另抽的示例，使用 pixel_17，最右的黑圖為精修與目標的絕對差。baxo/fit.png 為附件實測。
