# ONNX Runtime CPU 環境檢查

在專案根目錄執行 `work/ort311/bin/python outputs/runtime_check/check.py` 可重跑 lab-dgx 的檢查。此環境與原本的 work/env 分開。

在其他電腦上，使用 Python 3.11 建立虛擬環境後，進入本資料夾。Windows x64 使用 `python -m pip install -r x86_64-pc-windows-msvc.txt`。Linux x64 使用 `python -m pip install -r x86_64-unknown-linux-gnu.txt`。再執行 `python check.py`。

腳本以記憶體中的 ONNX Add 圖測試 batch 1 和 8，檢查執行引擎版本、CPU provider 和輸出值。linux_arm64.json 是 lab-dgx 的實測紀錄。兩份 x86-64 清單只驗證了可解析到二進位套件。此檢查不涵蓋模型準確率、大小或延遲。
