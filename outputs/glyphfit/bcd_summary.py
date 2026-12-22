"""Build the final offline Markdown report after evaluation and cross-checks."""
import csv,json,sys
from bcd_eval import ROOT,dest,seed
folder=dest if '--preview' not in sys.argv else ROOT.parents[1]/'work/bcd-preview'
def read(key):
    return list(csv.DictReader((folder/(key+'.csv')).open()))
def num(r,key):return int(r[key])
summary=read('summary')
bins=read('bins')
pairs=read('paired')
counts={r['wrong']:int(r['images']) for r in read('intersections')}
cov=json.loads((folder/'coverage.json').read_text())
n=cov['images']
union=n-counts['none']
assert sum(counts.values())==n and len(read('errors'))==union
for r in summary:
    assert num(r,'errors')==sum(v for k,v in counts.items() if r['model'] in k)
def cell(k,name):return next(r for r in bins if r['feature']==name and r['model']==k and r['bin']=='yes')
lines=['# Query-40 ｜ B、C、D 困難樣本分析','',
       f'每組在相同的 {n:,} 張新圖推論。種子 {seed}，涵蓋 {cov["unique_words"]:,} 個測試字串，各出現 {cov["min_per_word"]}～{cov["max_per_word"]} 次。B 重播原圖，C 加入局部變形，D 再加入低信心樣本。',
       '', '[離線錯圖瀏覽器](gallery.html) · [所有錯圖](errors.csv) · [低信心答對](near_miss.csv) · [完整數據](summary.csv)','',
       '|組別|整串錯圖|整串準確率|每百萬張錯圖 (95% 區間)|錯字數|i/l 互判占錯字|低信心答對|',
       '|---|---:|---:|---:|---:|---:|---:|']
for r in summary:
    lines.append(f"""|{r['model']}|{r['errors']}|{float(r['exact']):.5%}|{float(r['ppm']):.1f} ({float(r['low95']):.1f}–{float(r['high95']):.1f})|{r['char_errors']}|{int(r['il'])/int(r['char_errors']):.1%}|{r['near_miss']}|""")
lines+=['','## 共同錯誤','',f"去重後共 {union} 張錯圖。只有一組答錯的有 {sum(counts[k] for k in 'BCD')} 張，三組都錯的有 {counts['BCD']} 張。以下組合互斥。",'',
        ' | '.join(['組合','B','C','D','BC','BD','CD','BCD']),'---|---:|---:|---:|---:|---:|---:|---:',
        '錯圖數 | '+' | '.join(str(counts[k]) for k in ['B','C','D','BC','BD','CD','BCD']),'']
for r in pairs:
    p=float(r['p_exact']);a,b=r['pair']
    lines.append(f"- {a}、{b} 共同錯 {r['both']} 張。{a} 錯且 {b} 對有 {r['first_wrong_only']} 張，反向有 {r['second_wrong_only']} 張。配對檢定 p = {p:.4g}，"+('差異達校正後門檻。' if p<.05/3 else '不足以確定優劣。'))
lines+=['','每款只訓練一次。雙尾精確 McNemar 檢定以圖片配對，三次比較用 0.05/3 為門檻。區間反映測試抽樣差異，未涵蓋重新訓練或相同字串內的相關性。','','## 哪些條件風險較高？','','各格為條件內錯圖張數與相對該模型全體的風險倍率，條件可能重疊。','','條件|樣本數|B|C|D','---|---:|---:|---:|---:']
for key,title in [('high','重疊 ≥30%'),('extreme','重疊 ≥40%'),('il_j_40','中間 i/l、含 j 且重疊 ≥40%'),('no_il_high','中間無 i/l 且重疊 ≥30%'),('rotated','最大角差 ≥18°'),('size9','最大字級差 ≥9 pt')]:
    cells=[cell(k,key) for k in 'BCD']
    lines.append(f"{title}|{int(cells[0]['images']):,}|"+'|'.join(f"{r['errors']} 張 · {float(r['lift']):.1f}×" for r in cells))
lines+=['']
for k in 'BCD':
    r=cell(k,'high')
    t=next(v for v in read('top_pairs') if v['model']==k)
    lines.append(f"- {k} 的錯圖中 {float(r['share']):.1%} 具有至少 30% 的重疊。錯圖出現率最高的相鄰組合是 `{t['pair']}`，每萬次出現有 {float(t['per10k']):.2f} 次來自錯圖。")
lines+=['','重疊指相鄰兩字筆畫交集除以較小字的筆畫面積，取三對最大值。單字依原位置渲染並以紅色通道 ≥129 判定筆畫。間距是水平起筆點差。角度差及重疊的最大值可能來自不同位置。字母對以出現次數為分母，錯字不一定在該字母對內。低信心指整串答對，但至少一處前兩名機率差小於 0.5。同圖可屬於一組的錯圖與另一組的低信心圖。這些是測試時的模型行為，無法反推當時訓練池的歷史。','',
        '測試使用各組 best.pt 匯出的 ONNX，在記憶體額外讀取分類分數。所有錯圖及低信心圖均已重新生成、核對幾何參數，並以未修改 ONNX 單張核對三組輸出。完整預測分塊位於 outputs/glyphfit/models/replay/query40_50k/test_816320475。','']
for p in sorted(folder.glob('0*.png')):lines.append(f'![{p.stem}]({p.name})\n')
(folder/'README.md').write_text('\n'.join(lines))
