"""Replay only angle and scale from a 4d run. No optimization."""
import argparse, json
import gd_spacing
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from rule8 import layout, decode
from renderer import ROOT, D, mixed_render
from run import save, measure, discover

@torch.no_grad()
def generate(words, angle_rad, log_scale, integer=False):
    """Return uint8 RGB, X origins and (degrees, em px) per glyph."""
    meta = layout(words)
    size = meta[3] * log_scale.exp()
    q = torch.stack((torch.rad2deg(angle_rad), size), -1)
    if integer:
        q = q.round()
    # The spacing rule always uses discrete points and degrees.
    xs = [gd_spacing.origins(w,v) for w,v in zip(words,q.tolist())]
    z, x = decode(q, meta, rounded=True, origins=q.new_tensor(xs))
    alpha = mixed_render(words, z, 8)[:, 0].cpu().numpy()
    rgb = np.rint([2,109,223] + alpha[...,None]*np.array([253,146,32])).astype(np.uint8)
    return rgb, xs, q.tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=ROOT/'results/20261220-010039-280775')
    parser.add_argument('--input', type=Path, default=ROOT/'targets')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or ROOT/'generator_results'/(args.run.name+'-gd')
    src = args.run/'4d'
    files = sorted(src.glob('*/*.json'))
    assert files and {p.relative_to(src).with_suffix('.png') for p in files} == {
        p.relative_to(args.input) for _,group in discover(args.input) for p in group}
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(0,len(files),8):
        part = files[i:i+8]
        records = [json.loads(p.read_text()) for p in part]
        words = tuple(p.parent.name for p in part)
        assert all(r['word']==w and r['fields']==['tx_px','ty_px','angle_rad','log_scale']
                   for r,w in zip(records,words))
        params = torch.tensor([[v[2:4] for v in r['values']] for r in records],device=D)
        assert params.shape == (len(part),4,2)
        outputs = {mode:generate(words,*params.unbind(-1),integer=mode=='integer')
                   for mode in ['raw','integer']}
        _, xs, values = outputs['integer']
        outputs['gd'] = ([gd_spacing.render(w,v,x) for w,v,x in zip(words,values,xs)],xs,values)
        for j,p in enumerate(part):
            rel = p.relative_to(src).with_suffix('.png')
            target = np.asarray(Image.open(args.input/rel).convert('RGB'))[:,:,0]
            original = np.asarray(Image.open(src/rel).convert('RGB'))[:,:,0]
            baseline = measure(target,original)[0]
            assert abs(baseline-records[j]['IoU']) < 1e-8
            row = dict(word=words[j],file=rel.name,baseline16=baseline)
            for mode,(rgb,x,q) in outputs.items():
                dst = out/mode/rel
                dst.parent.mkdir(exist_ok=True,parents=True)
                Image.fromarray(rgb[j]).save(dst)
                row[mode] = measure(target,rgb[j][:,:,0])[0]
                row[mode+'_x'] = x[j]
                row[mode+'_angle_em'] = q[j]
            rows.append(row)
    save(out/'scores.csv',rows)
    summary = []
    for group in ['ALL',*sorted({r['word'] for r in rows})]:
        for mode in ('baseline16','raw','integer','gd'):
            v = np.array([r[mode] for r in rows if group=='ALL' or r['word']==group])
            summary.append(dict(word=group,mode=mode,n=len(v),mean=v.mean(),median=np.median(v),
                                p05=np.percentile(v,5),minimum=v.min(),ge99=int(sum(v>=.99)),lt95=int(sum(v<.95))))
    save(out/'summary.csv',summary)
    print(out,summary[:4])

if __name__=='__main__':
    main()
