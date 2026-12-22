from refine import *
import argparse
def fit():
    cli=argparse.ArgumentParser()
    cli.add_argument('word')
    cli.add_argument('image')
    cli.add_argument('--steps',type=int,default=30)
    cli.add_argument('--out',default='fit')
    args=cli.parse_args()
    assert len(args.word)==4 and all(x in letters for x in args.word)
    out=Path(args.out)
    out.mkdir(exist_ok=True)
    im=Image.open(args.image).convert('RGB')
    if im.height!=100 or im.width<100: raise ValueError('Expected height 100, width >= 100')
    alpha=((np.asarray(im)[:,:,0].astype('float32')-2)/253).clip(0,1)
    cols=np.where((alpha>.5).any(0))[0]
    left=max(0,min(im.width-100,round(float(cols[0]+cols[-1])/2-49.5)))
    y=t.tensor(alpha[None,None,:,left:left+100],device=D)
    a=bank()[[letters.index(c) for c in args.word],t.arange(4,device=D)][None]
    u,v,z=estimate(load_net('pixel_17'),a,y,args.steps)
    M=a.new_tensor([[49.5,0,49.5],[0,49.5,49.5],[0,0,1]])
    H=M@matrices(a,z)[0]@t.linalg.inv(M)
    H=H/H[:,2:3,2:3]
    info=dict(H_pixels=H.cpu().tolist(),word=args.word,left=left,steps=args.steps,z=z[0].cpu().tolist())
    strip=Image.new('RGB',(660,202),'#eff4fb')
    pen=ImageDraw.Draw(strip)
    for j,(name,x) in enumerate([('Source',compose(a)),('Target',y),('CNN',u),('Refined',v)]):
        pic=rgb(x)
        pic.save(out/(name+'.png'))
        strip.paste(pic.resize((150,150),Image.Resampling.NEAREST),(10+163*j,40))
        pen.text((12+163*j,8),name,font=ImageFont.truetype('DejaVuSans.ttf',18),fill='#132c49')
        info[name]={k:float(s) for k,s in metrics(x,y).items()}
    strip.save(out/'fit.png')
    (out/'fit.json').write_text(json.dumps(info,indent=2))
    print(left,info['CNN'],info['Refined'])
if __name__=='__main__': fit()
