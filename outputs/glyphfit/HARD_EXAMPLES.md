# OCR 訓練錯例檔

自本次修改後啟動的 Tiny、Replay、F、Rice4、Focus 和 CTC 訓練都會在每個模型輸出目錄寫入 `hard_examples.jsonl`。已結束的訓練不會補出歷史紀錄，已啟動的 Python 程序也要下次重啟才會載入。Replay Pool 的收集門檻、移除和替換不會刪除歷史錯例。

每行代表模型更新前的一次辨識事件。相同圖被重播多次可能出現多行。分析自然難度時只取 source 為 normal 的新圖，依照各窗口 progress.jsonl 的新圖數計算分母。含重播、刻意生成的困難圖或低信心答對時不能直接將行數當作訓練錯誤數。每個模型從一般新圖的滑動整串準確率首次達 99% 當步開始持續記錄，門檻排除困難生成圖和重播。按最近 2,000 步的總錯誤數和總樣本數計算，F 和 Replay 沿用 --online-every，未滿窗口時採已有步數。達標的首個窗口僅有部分紀錄，不宜直接以整個窗口為分母。

|欄位|定義|
|---|---|
|step、slot|從 1 起算的訓練步、從 0 起算的批內位置|
|seed、sample_index|資料種子與樣本索引，重播則為原樣本索引|
|source|normal、replay、mutation、focus，或 F 的 overlap、il_j、angle、size、other|
|truth、prediction|正確與訓練當下的預測字串|
|type|error 為整串錯誤。near_miss 為整串答對但至少一處前兩名的機率差小於 0.5，Replay 使用 --margin|
|confidence、margin|各位置最高機率的最小值、各位置前兩名機率差的最小值，兩者可來自不同位置。CTC 只取合併重複後非 blank 的輸出時間步，空輸出信心記為零|
|size_pt、clockwise_deg、x|實際輸入的四個字級、順時針角度和水平起筆點，保留局部變形結果|

支援 checkpoint 續跑的入口會還原紀錄長度。中斷時已寫入但尚未提交至 checkpoint 的尾段另存成帶時間戳的 interrupted.jsonl 檔案。搬移 checkpoint 時需連同各模型的錯例檔一起保留。

從專案根目錄還原一張圖，將第一個參數替換成實際檔案路徑。

```bash
PYTHONPATH=outputs/glyphfit work/env/bin/python - /path/to/hard_examples.jsonl <<'PY'
import json, sys
from PIL import Image
from hard_log import reconstruct
with open(sys.argv[1]) as stream:
    row = next(row for row in map(json.loads,stream) if row['type']=='error')
Image.fromarray(reconstruct(row)).save('example.png')
print(row)
PY
```

還原的是模型前處理之前的 120×100 RGB 圖片。需保留相同版本的字型與渲染程式。用 `work/env/bin/python outputs/glyphfit/test_hard_log.py` 檢查還原與續跑行為。
