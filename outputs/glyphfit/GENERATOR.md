# Target 生成器

[generate.py](generate.py) 選擇字級與角度，[gd_spacing.py](gd_spacing.py) 計算字母起點並透過 libgd 渲染。請保留 [assets](assets/) 的 Spicy Rice 字型與 OFL 授權。支援四個小寫英文字母，輸出 120 × 100 RGB PNG。

在 Ubuntu 安裝 libgd，再從儲存庫根目錄執行以下指令。可沿用主 README 的 Python 環境。

```bash
sudo apt install libgd3
python3 -m pip install numpy Pillow
python3 outputs/glyphfit/generate.py baxo iima aaaa --count 3 --seed 42 --out work/samples
```

輸出目錄需尚未存在。每個字串各有三張圖，第一張為 `work/samples/baxo/img_0001.png`。同層的 `samples.jsonl` 記錄字級、旋轉角度、x 起點與基線。若要直接在 Python 呼叫，可從根目錄執行以下程式。

```python
import random
from outputs.glyphfit.generate import generate

image, params = generate("baxo", random.Random(42))
image.save("baxo.png")
print(params)
```

重建實驗使用每張原圖各自還原的字級與角度，1,871 張的 RGB 像素都一致。只給字串會抽出新的形變。不同 libgd 或 FreeType 版本可能影響邊緣像素。原圖和逐張參數留在本機，生成新圖不需要它們。
