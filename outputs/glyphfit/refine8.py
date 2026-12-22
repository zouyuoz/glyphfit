"""Local discrete search from rule8.py's rounded eight parameters."""
from rule8 import ROOT,Path,layout,decode,mixed_render,Image,t,D,np,measure,json,save,time
import argparse

@t.no_grad()
def refine(words,y,q):
    meta=layout(words)
    def loss(v):
        e=mixed_render(words,decode(v,meta,True)[0],2)-y
        return e.square().mean((1,2,3))
    best=loss(q)
    for order in [range(4),reversed(range(4))]:
        for j in order:
            base=q.clone()
            for da,ds in [(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,1),(-1,1),(1,-1),(-2,0),(2,0)]:
                v=base.clone()
                v[:,j,0]=(v[:,j,0]+da).clamp(-10,10)
                v[:,j,1]=(v[:,j,1]+ds).clamp(30,75)
                e=loss(v)
                q=t.where((e<best)[:,None,None],v,q)
                best=t.minimum(best,e)
    return q

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path,help='rotated rule8 result directory')
    cli.add_argument('--input',type=Path,default=ROOT/'targets')
    args=cli.parse_args()
    src=args.run/'integer'
    files=sorted(src.glob('*/*.json'))
    assert files and (args.run/'summary.csv').exists()
    out=args.run/'discrete'
    out.mkdir(exist_ok=False)
    rows=[]
    for i in range(0,len(files),96):
        part=files[i:i+96]
        words=tuple(p.parent.name for p in part)
        q=t.tensor([json.loads(p.read_text())['values'] for p in part],device=D)
        reds=np.stack([np.asarray(Image.open(args.input/p.relative_to(src).with_suffix('.png')).convert('RGB'))[:,:,0] for p in part])
        y=((t.tensor(reds,device=D).float()-2)/253).clamp(0,1)[:,None]
        q=refine(words,y,q)
        z,x=decode(q,layout(words),True)
        pred=t.cat([mixed_render(words[j:j+8],z[j:j+8],8) for j in range(0,len(part),8)])
        rgb=np.rint(np.array([2,109,223])+pred[:,0].cpu().numpy()[...,None]*np.array([253,146,32])).astype(np.uint8)
        for p,r,img,v,xs in zip(part,reds,rgb,q.tolist(),x.tolist()):
            dst=out/p.relative_to(src)
            dst.parent.mkdir(exist_ok=True,parents=True)
            Image.fromarray(img).save(dst.with_suffix('.png'))
            score,mse=measure(r,img[:,:,0])
            dst.write_text(json.dumps(dict(word=p.parent.name,IoU=score,fields=['angle_deg','em_px'],values=v,derived_x=xs,baseline=68),indent=2))
            rows.append(dict(word=p.parent.name,file=p.with_suffix('.png').name,IoU=score,MSE=mse))
    save(out/'scores.csv',rows)
if __name__=='__main__':main()
