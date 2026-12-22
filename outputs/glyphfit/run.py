import argparse, csv, json, re, sys, time
from datetime import datetime
from pathlib import Path
from PIL import Image
import numpy as np
import torch as t
from renderer import ROOT,D,fit_batch,params,inverse

def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def discover(folder):
    if not folder.is_dir():sys.exit(f'Missing input directory: {folder}')
    groups=[]
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir() or sub.name.startswith('.'):continue
        files=sorted((p for p in sub.iterdir() if p.is_file() and p.suffix.lower()=='.png' and not p.name.startswith('.')),key=lambda p:re.sub(r'\d+',lambda m:m[0].zfill(16),p.name))
        if not re.fullmatch('[a-z]{4}',sub.name) or not files:
            print('Skipped directory (expected four lowercase letters and PNGs):',sub)
            continue
        for path in files:
            with Image.open(path) as im:
                if im.size!=(120,100):sys.exit(f'{path}: expected 120x100, got {im.size}')
        groups.append((sub.name,files))
    if not groups:sys.exit(f'No input found. Place images under {folder}/abcd/*.png')
    return groups

def measure(target,pred):
    a,b=target>128,pred>128
    return float((a&b).sum()/max(1,(a|b).sum())),float(np.mean(((target.astype(float)-pred)/253)**2))

def run():
    cli=argparse.ArgumentParser()
    cli.add_argument('--input',type=Path,default=ROOT/'targets')
    cli.add_argument('--out',type=Path,default=None)
    cli.add_argument('--model',choices=['4','5','both'],default='both')
    cli.add_argument('--batch',type=int,default=256)
    cli.add_argument('--init',choices=['center','wide','layout','auto'],default='auto',help='auto: layout, then retry low-IoU images with wide bounds and centered initialization')
    args=cli.parse_args()
    if args.batch<1:cli.error('batch must be positive')
    groups=discover(args.input)
    out=args.out or ROOT/'results'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True,exist_ok=False)
    print(f'{D} | {len(groups)} folders | {sum(len(g[1]) for g in groups)} images | {out}',flush=True)
    models=[4,5] if args.model=='both' else [int(args.model)]
    data=[];summary=[]
    paths=[p for _,files in groups for p in files]
    for start in range(0,len(paths),args.batch):
        part=paths[start:start+args.batch]
        reds=np.stack([np.asarray(Image.open(p).convert('RGB'))[:,:,0] for p in part])
        y=((t.tensor(reds,device=D).float()-2)/253).clamp(0,1)[:,None]
        words=tuple(p.parent.name for p in part)
        rows=[dict(word=p.parent.name,file=p.name) for p in part]
        for d in models:
            tick=time.perf_counter()
            z,u=fit_batch(words,y,d,'layout' if args.init=='auto' else args.init)
            chosen=['layout' if args.init=='auto' else args.init]*len(part)
            if args.init=='auto':
                def iou_batch(prediction,target):
                    fg=prediction>.5
                    ref=target>.5
                    return (fg&ref).sum((1,2,3))/(fg|ref).sum((1,2,3)).clamp_min(1)
                score=iou_batch(u,y)
                ids=(score<.99).nonzero().flatten()
                if len(ids):
                    retry=ids.tolist()
                    zr,ur=fit_batch([words[j] for j in retry],y[ids],d,'wide')
                    better=iou_batch(ur,y[ids])>score[ids]
                    selected=ids[better]
                    z[selected]=zr[better]
                    u[selected]=ur[better]
                    for j in selected.tolist():chosen[j]='wide'
                    print(f'Retried {len(ids)}, improved {len(selected)}',flush=True)
            pred=np.rint(np.array([2,109,223])+u[:,0].cpu().numpy()[...,None]*np.array([253,146,32])).astype(np.uint8)
            mat=t.linalg.inv(homogeneous(inverse(words,z))).cpu().numpy()
            v=params(z).cpu().numpy()
            for i,p in enumerate(part):
                word=words[i]
                dest=out/f'{d}d'/word
                dest.mkdir(exist_ok=True,parents=True)
                dst=dest/p.name
                Image.fromarray(pred[i]).save(dst)
                iou,mse=measure(reds[i],pred[i,:,:,0])
                rows[i][f'IoU_{d}']=iou
                rows[i][f'MSE_{d}']=mse
                rows[i][f'init_{d}']=chosen[i]
                dst.with_suffix('.json').write_text(json.dumps(dict(word=word,IoU=iou,fields=['tx_px','ty_px','angle_rad','log_scale','half_log_aspect'][:d],values=v[i].tolist(),H_pixels=mat[i].tolist()),indent=2))
            print(f'{len(set(words))} folders [{start+1}-{start+len(part)}] {d}D: {np.mean([r[f"IoU_{d}"] for r in rows]):.4%}  {time.perf_counter()-tick:.2f}s',flush=True)
        if len(models)==2:
            for row in rows:row['gain_5_minus_4_pp']=100*(row['IoU_5']-row['IoU_4'])
        data.extend(rows)
        save(out/'scores.csv',data)
    for group in [x[0] for x in groups]+['ALL']:
        for d in models:
            v=np.array([r[f'IoU_{d}'] for r in data if group=='ALL' or r['word']==group])
            summary.append(dict(word=group,dof=d,n=len(v),mean=v.mean(),median=np.median(v),minimum=v.min(),maximum=v.max(),at_least_99=int((v>=.99).sum())))
            if group=='ALL':print(f'{d}D  mean {v.mean():.4%}  min {v.min():.4%}  >=99% {sum(v>=.99)}/{len(v)}')
    save(out/'summary.csv',summary)
    print('Results:',out)

def homogeneous(inv):
    m=t.eye(3,device=D).repeat(len(inv),4,1,1)
    m[:,:,:2,:]=inv
    return m
if __name__=='__main__':run()
