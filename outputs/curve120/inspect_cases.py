from experiment import *
import report
from matplotlib import font_manager
from PIL import ImageFont
def inspect():
    a,b,y,z,idx=data()
    s=report.synthetic()
    for seed in (0,17):
        zz=np.concatenate([np.load(f'runs/{seed}_{j}.npz')['z'] for j in range(16)],axis=1)
        s[seed]['z']=zz
    # Re-render examples from the stored local parameters.
    cases=np.argsort(s[0]['iou'][-1])[:4]
    font=font_manager.findfont('DejaVu Sans')
    canvas=Image.new('RGB',(1080,876),'#eff4f7')
    pen=ImageDraw.Draw(canvas)
    def label(x,y,s,n=17):
        pen.text((x,y),s,fill='#143048',font=ImageFont.truetype(font,n))
    label(14,15,'Lowest four Identity IoUs after 1,000 steps',24)
    for j,name in enumerate(['Target','Identity  30','CNN  30','Identity  1,000','CNN  1,000']):label(126+189*j,62,name)
    for row,ii in enumerate(cases):
        i=int(ii)
        word=''.join(letters[k] for k in idx[i].tolist())
        top=92+194*row
        label(14,top+48,word,20)
        label(14,top+78,'#'+str(i),15)
        canvas.paste(rgb(y[i]).resize((180,150),Image.Resampling.NEAREST),(126,top))
        for j,(seed,which) in enumerate([(0,3),(17,3),(0,7),(17,7)]):
            v=t.tensor(s[seed]['z'][which,i:i+1],device=D)
            img=compose(transform(a[i:i+1],v))
            score=s[seed]['iou'][which,i]
            assert abs(float(metrics(img,y[i:i+1])['IoU'])-score)<.002
            x=126+189*(j+1)
            canvas.paste(rgb(img).resize((180,150),Image.Resampling.NEAREST),(x,top))
            label(x+33,top+153,f'IoU {score:.2%}',16)
    canvas.save('hard_cases.png')
    np.savez_compressed('test_inputs.npz',idx=idx.cpu().numpy(),z=z.cpu().numpy())
if __name__=='__main__':inspect()
