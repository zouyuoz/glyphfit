"""Recreate overnight01 charts with work/ctc311/bin/python (errors) or work/env/bin/python (curves)."""
import csv, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from generate import ROOT, generate
from split_ocr import vocabulary

run = ROOT/'models/tiny/overnight01'
out = ROOT.parents[1]/'reports/tiny-50k'
out.mkdir(exist_ok=True,parents=True)
fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

def errors():
    from benchmark_tiny import dest, names, seed, session
    from ctc_common import preprocess
    ids=np.load(dest/'ids.npy',mmap_mode='r')
    y,p=ids[0],ids[1+names.index('query-xs')]
    engine=session('query-xs')
    words=vocabulary('test')
    (out/'originals').mkdir(exist_ok=True)
    sheet=Image.new('RGB',(1520,1510),'#eef3f8')
    draw=ImageDraw.Draw(sheet)
    def label(x,y,text,size,color='#132e48'):
        draw.text((x,y),text,font=ImageFont.truetype(fontpath,size,index=3),fill=color,anchor='lt')
    label(30,24,'Query-XS   /   百萬張測試中的 16 張錯圖',38)
    label(32,86,'左側為模型預測，右側為正確答案。彩色字母標出差異，圖片放大至 2 倍。',23)
    mono=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',40)
    rows=[]
    for j,i in enumerate(np.flatnonzero((y!=p).any(1))):
        rng=random.Random(f'tiny-eval/{seed}/{i}')
        word=rng.choice(words)
        im,_=generate(word,rng)
        pred=''.join(chr(96+int(c)) for c in p[i])
        assert word==''.join(chr(96+int(c)) for c in y[i])
        np.testing.assert_array_equal(engine.run(None,{'input1':preprocess(im,120,100)[None]})[0][0,::2],p[i])
        im.save(out/'originals'/f'{j+1:02}_{i}_{word}.png')
        rows.append([i,pred,word,1+int(np.argmax(p[i]!=y[i]))])
        x=24+370*(j%4); top=138+340*(j//4)
        draw.rounded_rectangle((x,top,x+354,top+324),14,fill='white')
        label(x+18,top+11,f'{j+1:02}    /    #{i:06}',17,'#56728b')
        sheet.paste(im.resize((240,200),Image.Resampling.NEAREST),(x+57,top+39))
        for offset,title,text,col in [(42,'預測',pred,'#c23141'),(212,'正解',word,'#008561')]:
            label(x+offset+27,top+247,title,17,col)
            for k,c in enumerate(text):
                draw.text((x+offset+25*k,top+271),c,font=mono,anchor='lt',fill=col if word[k]!=pred[k] else '#18293c')
    assert len(rows)==16
    sheet.save(out/'query-xs-errors.png')
    with (out/'errors.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['index','predicted','correct','position'])
        writer.writerows(rows)

def curves():
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FixedLocator,StrMethodFormatter
    font=FontProperties(fname=fontpath)
    data={}
    for row in csv.DictReader((run/'summary.csv').open()):
        name=row['model']
        data[name]=np.array([(r['step']/1000,r['val_errors']) for r in map(json.loads,(run/name/'progress.jsonl').read_text().splitlines())])
    for late in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(15,9),facecolor='#f3f7fb')
        fig.subplots_adjust(left=.06,right=.97,bottom=.09,top=.805,wspace=.16,hspace=.36)
        fig.text(.06,.93,'Tiny OCR    /    '+('最後 10,000 步' if late else '完整 50,000 步')+'驗證曲線',fontproperties=font,fontsize=24,color='#112e48')
        fig.text(.06,.875,'橫軸為訓練步數（千步），縱軸為固定 10,000 張驗證圖中的整串錯誤數。'+('各圖縱軸範圍不同，相同數值的曲線會重疊。' if late else '使用對稱對數刻度，淡線為原始值，粗線為最近 5 次平均。'),fontproperties=font,fontsize=14)
        for ax,fam in zip(axes.flat,['dense','shared','query','dw']):
            ax.set_title(fam.upper(),loc='left',fontweight='bold',fontsize=15)
            for size,col in zip(['xs','xxs','nano'],['#0063c6','#ca4c07','#00846a']):
                x,y=data[fam+'-'+size].T
                if late:
                    ax.plot(x[-21:],y[-21:],'.-',color=col,label=size.upper(),lw=1.6)
                else:
                    ax.plot(x,y,color=col,alpha=.23,lw=1)
                    ax.plot(x[4:],np.convolve(y,np.ones(5)/5,'valid'),color=col,label=size.upper(),lw=2)
            if not late:
                ax.set_yscale('symlog',linthresh=1)
                ax.set_ylim(-.1,10000)
                ax.yaxis.set_major_locator(FixedLocator([0,1,10,100,1000,10000]))
                ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
            else:
                ax.set_ylim(bottom=-.2)
            ax.set_xlim(40 if late else 0,50)
            ax.grid(alpha=.2)
            ax.spines[:].set_visible(False)
            ax.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1),frameon=False)
        fig.savefig(out/('validation-last10k.png' if late else 'validation.png'),dpi=140)
        plt.close(fig)

if __name__=='__main__':
    errors() if sys.argv[1]=='errors' else curves()
