"""Recover the union of errors and near misses. Verify unmodified exported ONNX predictions."""
import csv,json,sys,io,base64,hashlib
import numpy as np
import onnxruntime as ort
from bcd_eval import dest,ROOT,cache,paths,sample,preprocess,block
from PIL import Image,ImageDraw,ImageFont
from generate import render

folder=ROOT.parents[1]/'work/bcd-preview' if '--preview' in sys.argv else dest
meta=json.loads((dest/'manifest.json').read_text())
sessions=[]
for p in paths:
    assert meta['sha256'][p.parent.name]==hashlib.sha256(p.read_bytes()).hexdigest()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    sessions.append(ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider']))
records={}
for filename in ['errors','near_miss']:
    for row in csv.DictReader((folder/(filename+'.csv')).open()):
        records[int(row['index'])]=row
cases=[]
common=[]
for i,r in sorted(records.items()):
    im,m=sample(i)
    w=m['word']
    assert w==r['truth']
    for k in ['size_pt','clockwise_deg','x']:
        assert m[k]==json.loads(r[k])
    glyphs=[render(c,[(a,s*4/3)],[x])[:,:,0]>=129 for c,s,a,x in zip(w,m['size_pt'],m['clockwise_deg'],m['x'])]
    overlap=[(u&v).sum()/min(u.sum(),v.sum()) for u,v in zip(glyphs,glyphs[1:])]
    np.testing.assert_allclose(overlap,json.loads(r['overlap']),atol=1e-6)
    for k,s in zip('BCD',sessions):
        ids=s.run(None,{'input1':preprocess(im,120,100)[None]})[0][0]
        assert r[k]==''.join(chr(96+int(z)) for z in ids[::2]) and not ids[1::2].any()
    b=io.BytesIO()
    im.save(b,format='PNG')
    cases.append(dict(r,image=base64.b64encode(b.getvalue()).decode('ascii')))
    if r['wrong']=='BCD':common.append((i,r,im))
print('Verified all',len(cases),'union error/near images and',len(common),'joint errors',flush=True)
template="""<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Query-40 · 錯圖瀏覽</title>
<style>
body{font:16px system-ui;color:#18334a;background:#eef3f8;margin:auto;max-width:1440px;padding:2vw}header{position:sticky;top:0;background:#eef3f8;padding:12px 0}h1{font-size:26px;margin:0}
p{line-height:1.5}select,button,input{font:inherit;border-radius:6px;border:1px solid #9cb2c9;padding:6px;margin:3px;background:white}
main{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(285px,1fr))}
article{background:white;padding:15px;text-align:center;border-radius:10px;max-width:400px}
img{image-rendering:pixelated;width:240px;display:block;margin:10px auto}
small{color:#52667a}code{font:600 21px monospace}b{color:#ba3614}.ok{color:#007966}footer{margin:20px 0}#num{font-weight:600}a{color:#18508c}
</style><header><h1>Query-40 · B / C / D 錯圖瀏覽</h1>
<p>藍底為原始測試圖，點圖可下載原尺寸。紅字為錯字，綠字為正解。低信心指答對且至少一個位置前兩名機率差小於 0.5。</p>
<select id="group"><option value="any">任一答錯</option><option>BCD</option><option>BC</option><option>BD</option><option>CD</option><option>B</option><option>C</option><option>D</option><option value="near">任一低信心</option></select>
<select id="extra"><option value="all">全部錯誤類型</option><option value="il">含 i / l 互判</option><option value="other">排除 i / l 互判</option><option value="hi">重疊 ≥ 30%</option><option value="lo">重疊 &lt; 30%</option></select>
<input id="text" placeholder="正解或圖片編號" size=15>
<button id="prev">上一頁</button><button id="next">下一頁</button> <span id="num"></span>
<small> B、C、D 代號為精確錯誤組合，例如 BC 表示只有 B、C 答錯。</small></header>
<main></main><footer>角度為順時針度數。重疊為三對相鄰字母的最大筆畫重疊率。各模型右側數值為四個位置中最小的前兩名機率差。</footer>
<script>
const data=DATASET, get=id=>document.getElementById(id);
let page=0;
function display(){
 const g=get('group').value,e=get('extra').value,q=get('text').value.toLowerCase();
 const filtered=data.filter(r=>{
 const il=['B','C','D'].some(k=>[...r.truth].some((c,i)=>['il','li'].includes(c+r[k][i])));
 return (g=='any'?r.wrong!='none':g=='near'?r.near!='none':r.wrong==g)
 &&(e=='all'||e=='il'&&il||e=='other'&&!il||e=='hi'&&+r.max_overlap>=.3||e=='lo'&&+r.max_overlap<.3)
 &&(r.truth.includes(q)||r.index.includes(q))});
 get('prev').disabled=page==0;get('next').disabled=(page+1)*24>=filtered.length;
 get('num').textContent=filtered.length+' 張 · 第 '+(page+1)+' 頁';
 document.querySelector('main').innerHTML=filtered.slice(page*24,page*24+24).map(r=>
 '<article><small>#'+r.index+' · 答錯 '+r.wrong+' · 低信心 '+r.near+'</small><a download="'+r.index+'_'+r.truth+'.png" href="data:image/png;base64,'+r.image+'"><img src="data:image/png;base64,'+r.image+'"></a><code class=ok>'+r.truth+'</code>'+
 ['B','C','D'].map(k=>'<div>'+k+'　<code>'+[...r[k]].map((c,i)=>c==r.truth[i]?c:'<b>'+c+'</b>').join('')+'</code>　<small>'+(+r[k+'_margin']).toFixed(4)+'</small></div>').join('')+
 '<p>重疊 '+(100*r.max_overlap).toFixed(1)+'%<br>字級 '+r.size_pt+'<br>角度 '+r.clockwise_deg+'</p></article>').join('')
}
for(const id of ['group','extra','text'])get(id).oninput=()=>{page=0;display()}
get('prev').onclick=()=>{page--;display()};get('next').onclick=()=>{page++;display()};display();
</script></html>"""
(folder/'gallery.html').write_text(template.replace('DATASET',json.dumps(cases,separators=(',',':'))))
if common:
    mono='/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
    sheet=Image.new('RGB',(1320,100+300*((len(common)+4)//5)),'#eff4f9')
    draw=ImageDraw.Draw(sheet)
    def label(x,y,s,size,color='#12334a'):
        draw.text((x,y),s,fill=color,font=ImageFont.truetype(mono,size),anchor='lt')
    label(20,20,f'B + C + D   /   {len(common)} shared errors',30)
    label(20,66,'ID    Truth (green)    Predictions: B / C / D',18)
    for j,(idx,row,im) in enumerate(common):
        x,y=12+j%5*264,100+j//5*300
        sheet.paste(im.resize((240,200),Image.Resampling.NEAREST),(x,y))
        label(x,y+212,str(idx),20)
        label(x+150,y+208,row['truth'],26,'#00735e')
        label(x,y+248,' / '.join(row[k] for k in 'BCD'),21,'#ad3110')
    sheet.save(folder/'07-shared.png')
