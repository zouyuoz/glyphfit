"""Predict a normalized source-to-target homography from two blue/white images."""
from train import *

def alpha(path):
    image=Image.open(path).convert('RGB')
    if image.size!=(128,128): raise ValueError('Expected 128x128 RGB')
    return t.tensor((np.asarray(image,dtype=np.float32)[:,:,0]-2)/253).clamp(0,1)

@t.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('source')
    p.add_argument('target')
    p.add_argument('--output',default='prediction.png')
    args=p.parse_args()
    model=net()
    model.load_state_dict(t.load(args.checkpoint,map_location=device,weights_only=True)['model'])
    model.eval()
    path=args.checkpoint.parent
    m=path.name.split('_')[0]
    config=json.loads((path.parent/'config.json').read_text())
    x=t.stack([alpha(args.source),alpha(args.target)])[None].to(device)
    inp=x.clone()
    if config.get('target_only'): inp[:,0]=0
    h=decode(m,model(inp))
    if not (t.isfinite(h).all() and t.linalg.det(h).item()>1e-6 and h[:,2,:2].abs().sum()<.999):
        raise ValueError('Invalid prediction')
    rgb(warp(x[:,:1],h)).save(args.output)
    print(json.dumps({'H':h[0].tolist(),**{k:v[0].tolist() for k,v in labels(h).items()}},indent=2))
if __name__=='__main__': main()
