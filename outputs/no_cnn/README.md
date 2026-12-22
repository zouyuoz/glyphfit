# 四字母重建 • 無 CNN 版本

建議以每個字母五個自由度開始。fit5.py 只最佳化 4×5 個未知數，無模型權重。四字及其順序已知，輸入 120×100 藍底白字 PNG，Spicy Rice，短字高 30 px。用 Python 3.12、PyTorch、NumPy、Pillow。報表另外用 Matplotlib、DejaVu Sans。

```bash
python fit5.py sihe /path/to/sihe/image_5_1.png --out single
```

prediction.png 為重建圖，result.json 包含 IoU、每字水平與垂直位移（px）、旋轉（rad，畫面順時針）、對數尺度 s、半對數長寬比 r，及 source 到 target 的像素座標矩陣。縮放量為 exp(s+r) 和 exp(s−r)。四字初始水平中心 28、49、70、91，y=49.5。位移相對這些中心，固定為零意味著禁止沿該軸平移。刪除位移的影響包含固定排版和實際目標之間的偏移。

## 如何解讀

- prior.csv 是原有 CNN 和外接框起點擇優的成績。scores.csv 是完全不讀 CNN 權重，只從外接框中心位移起步的八參數版本。舊版有 10 張選用 CNN 起點，重新測試後所有 40 張 IoU 都與舊版相同。IoU 相同不保證矩陣或連續像素值相同。
- comparison.csv 中 full 為每字八參數。no_ 開頭的實驗把四字的同一項參數一起固定為零，從完整解出發讓其餘參數補償，衡量能否省略。control 是沒有移除參數的額外精修對照。drop_pp 是完整模型與測試版本的平均 IoU 差，以百分點計。per_image.csv 中 IoU 為 0–1。
- positions_mean.csv 逐次只把一個位置的一項參數設零，其餘 31 個值保持不動。positions.csv 共 40×4×8 次，測的是直接影響，並未讓其他參數補償。負數表示原本以 MSE 求解的結果在二值 IoU 上略有改善。不同位置的字形與遮擋分布不同。
- affine、five、four 分別為從頭配準的六、五、四參數版本，依序移除兩個透視項、剪切、長寬比。calibrated 只估四個變量，每字的長寬比另取其他 39 張中同字母的八參數擬合平均，排除測試圖整張。只涵蓋 13 種字母，無法據此推論未見字母。glyphs.csv 為描述性全體統計。warm_ 開頭的組別改用完整八參數解初始化，用來檢查局部最佳解對結果的影響，不能視為獨立四參數或五參數推論。
- 五參數重建與數值存於 five，八參數在 predictions，原始試驗陣列在 runs。從頭配準以多尺度 120 步、原尺寸 160 步，再以 4× 精修（完整版本 220 步，簡化版本 100 步），最後 8× 渲染。逐類刪除的位移、旋轉、縮放另試多尺度和原尺寸後比較 MSE，再用 4× 精修 100 步。其他單項及 warm_ 實驗使用 65 步 4× 精修。原圖和重建皆以 R > 128 為前景。精修目標為連續 alpha MSE。不同迭代次數與局部解可能影響微小差距。
- 僅描述這 40 張圖的外觀配準，沒有真實參數標籤。無法由此確定原製圖軟體的變換，亦不能推論一般投影變換可以刪除透視項。

## 重現

複製程式、assets 和 prior.csv 至新的工作目錄，以下依序使用同一份原始壓縮檔。已存在的 runs 會被 ablate.py 沿用。CUDA 上末位可能略有差異。

```bash
python test_iou.py targets.zip
python report.py targets.zip
python ablate.py targets.zip
python calibrated.py targets.zip
python warm.py targets.zip
python positions.py targets.zip
python verify.py targets.zip
python summarize.py
```
