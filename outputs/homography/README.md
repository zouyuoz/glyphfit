# 從兩張字母圖預測投影變換

研究問題是輸出八個數字的方式如何影響學習。所有主要實驗共用 CNN、影像順序、初始化、固定訓練步數與測試集。研究的是平面投影，尚未使用真實投影機或相機資料。

## 從哪裡看起

- `samples.png` 每組依序為原圖、目標、真實網格。橙色代表外框，網格縮小顯示以容納超出畫布的部分。`samples.npz` 保存這 26 組 alpha 圖、字母、矩陣及四套標籤。
- `Raw.png`、`Corners.png`、`Geometric.png`、`Basis.png` 每列只變動一個量，三欄依序為負值、零、正值。示意幅度依表示法調整。
- `comparison.png` 顯示主實驗平均值和種子間樣本標準差。`phase1/summary.csv` 按組摘要，`runs.csv` 保留每次測量。各組同名 PNG 包含曲線、按字母分組的誤差、分布和形變幅度散點圖。
- 每個執行目錄都有 `history.csv`、`model.pt`、`pred.npz` 和 `test.json`。比較圖使用相同的 a、i、o、w，差異圖為 alpha 絕對誤差，黑色代表零。overfit 目錄的 test 分數是訓練集回測。
- `phase2` 補上 Geometric 的四個額外 loss，另三組沿用 phase1。`transfer.csv` 是不同分布的平均網格誤差，`generalization.csv` 是原始紀錄。

## 重現

在此目錄以 Python 3.12 執行。這次使用 GB10、PyTorch 2.14.1+cu130、NumPy 2.5.5、Pillow 13.0.0、Matplotlib 3.11.2。主機另需 DejaVu Sans 供圖表標題及跨字體測試使用。Spicy Rice Regular 與 OFL 已從 [Google Fonts](https://github.com/google/fonts/tree/main/ofl/spicyrice) 保存到 assets。建議先裝好對應硬體的 PyTorch。

```bash
python -m pip install -r requirements.txt
python check.py
python preview.py
python train.py --out overfit --steps 200 --interval 20 --overfit --seeds 7 --losses mse --methods Geometric
python train.py --out pilot --steps 100 --interval 25 --seeds 7
python train.py --steps 1000 --interval 100
bash extra.sh
python generalize.py
python report.py
```

已完成的組合會跳過，中斷後重跑相同命令會讀取最近一次評估時的模型、AdamW、抽樣狀態及曲線。完全重訓可將程式、assets 和 requirements 複製到新目錄。另做探索時用新的 `--out`，可用 `--help` 查看選項。CPU 亦可執行，跨裝置的亂數、浮點運算和 CUDA 反向傳播可能不同。執行時間含驗證與前面各步的存檔，部分實驗同時執行，秒數不宜用來排名。

## 資料與座標

- 128×128 白字 #FFFFFF，底色與補邊 #026DDF。將字形裁到墨跡邊界後等比縮放，最多高 83、寬 90 px，置中。以兩張 alpha 圖當輸入，無字母 ID 或參數。線上均勻抽 a–z，驗證 520 張、測試 1,300 張，按字母平衡，每字分別 20、50 張。測試指新的變換，同字母仍使用同一原圖。
- 左上 (−1,−1)，右下 (1,1)，x 向右，y 向下，正角度在畫面順時針。角點依左上、右上、右下、左下，交錯排列 x,y。列向量形式的點以 H 左乘，source 映至 target。warp 以伴隨矩陣做逆向取樣，齊次除法消除比例，雙線性、align_corners=True。1 單位為 63.5 px。
- H = T R S K P。依序抽 tx、ty、旋轉、s、r、水平剪切、p、q，各以零為中心獨立均勻抽樣，半寬分別為 0.15、0.15、15°、0.15、0.10、0.15、0.10、0.10。旋轉用弧度，縮放為 exp(s+r)、exp(s−r)，故 r 是兩軸縮放比對數的一半。分母在原圖至少 0.8，行列式為 exp(2s)。容許輕微裁邊，固定測試集有 9 張的字形碰到邊界（alpha > 0.5）。
- Raw 輸出 H−I 的前八項。Corners 輸出四角位移，以正方形的閉式解復原 H。Geometric 輸出上述生成參數。Basis 將角點位移投影至八個正交單位向量。所有方法都以完整投影映射內部點。

## 比較規則

CNN 先平均池化，再四層 stride 2 卷積、BatchNorm、ReLU，保留 4×4 空間特徵，接 128 維隱藏層和零初始化輸出層，共 178,920 個參數。AdamW 學習率 0.001、weight decay 0.01、梯度範數上限 5。每組三個種子 11、22、33，每次 1,000 步 × 64 組。每 100 步驗證，使用最後一步，未按測試成績挑 checkpoint。每個種子的線上抽樣器以 9000 加種子初始化，驗證、測試、估計標準差分別為 8101、8102、8103。

mse 是原參數均方誤差。std 除以另外抽取的 32,768 組訓練分布標籤的逐維標準差後再算 MSE。grid 與 corner 平均各點的平方歐氏距離。pixel 比較 alpha，multi 等權平均 128、64、32、16、8 解析度的 MSE，hybrid 為 grid 加 multi，權重未調參。target 將原圖通道歸零，holdout 只在 a–t 訓練。兩者都用 Geometric + mse。跨分布測試另含大寫、數字、1.5 倍參數範圍、DejaVu Sans、各角分量均勻抽 ±0.4。不同抽樣法的形變強度沒有配對。

評估先取每張圖 9×9 網格或四角的平均歐氏距離，再計算跨影像平均、中位數及 P95。無效預測包含非有限數、分母最小值不超過 0.001 或行列式不超過 1e−6，分開計數且排除於誤差。first_below_6 是首次觀測驗證網格低於 6 px 的步數。不同參數空間的訓練 loss 數字不可直接互比。

## 用自己的圖片試跑

使用相同規格的兩張 128×128 藍底白字 RGB 圖片，程式由紅色通道還原 alpha，輸出正規化的 source → target 矩陣和四種表示法。請保留 checkpoint 的目錄結構。

```bash
python predict.py phase1/Corners_mse_11/model.pt example_source.png example_target.png --output example_prediction.png > example.json
```

完整結果請見 [RESULTS.md](RESULTS.md)。用 `python audit.py` 可核對 66 次評估的變換、字母順序與有限值，並產生 letters.csv。
