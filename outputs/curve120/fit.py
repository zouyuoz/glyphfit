from experiment import *
import argparse
def inputs(word,file):
    if len(word)!=4 or not all(c in letters for c in word): raise ValueError('Expected four lowercase letters')
    im=Image.open(file).convert('RGB')
    if im.size!=(120,100):raise ValueError('Expected 120x100. No automatic crop or resize.')
    y=t.as_tensor(((np.asarray(im,dtype=np.float32)[:,:,0]-2)/253).clip(0,1),device=D)[None,None]
    a=bank()[[letters.index(c) for c in word],t.arange(4,device=D)][None]
    return a,y
def hpixels(a,z):
    M=a.new_tensor([[59.5,0,59.5],[0,49.5,49.5],[0,0,1]])
    H=M@matrices(a,z)[0]@t.linalg.inv(M)
    return (H/H[:,2:3,2:3]).cpu().tolist()
def benchmark(word,file,out,reps,seeds):
    out=Path(out)
    out.mkdir(exist_ok=True)
    a,y=inputs(word,file)
    nets={s:start_net(s) for s in seeds}
    for net in nets.values():solve(net,a,y,[0,20])
    rows=[]
    for rep in range(reps):
        for k in (seeds if rep%2==0 else seeds[::-1]):
            result=solve(nets[k],a,y)
            for step,sec,iou,bf,mse,z in evaluate(result,a,y):
                rows.append([rep,k,step,sec*1e3,iou[0],bf[0],mse[0]])
                if rep==0:
                    z=t.tensor(z,device=D)
                    im=compose(transform(a,z))
                    rgb(im).save(out/f'{k}_{step}.png')
                    (out/f'{k}_{step}.json').write_text(json.dumps(dict(word=word,z=z[0].tolist(),H_pixels=hpixels(a,z)),indent=2))
        print('repeat',rep+1,flush=True)
    np.savetxt(out/'times.csv',rows,delimiter=',',comments='',header='repeat,seed,steps,ms,iou,bf1,mse',fmt=['%d','%d','%d','%.6f','%.9g','%.9g','%.9g'])
    rgb(compose(a)).save(out/'source.png')
    rgb(y).save(out/'target.png')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('word')
    cli.add_argument('image')
    cli.add_argument('--out',default='fit')
    cli.add_argument('--reps',type=int,default=1)
    cli.add_argument('--seeds',type=int,nargs='+',default=[0,17])
    args=cli.parse_args()
    benchmark(args.word,args.image,args.out,args.reps,args.seeds)
