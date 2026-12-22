from renderer import ROOT,texture,outline,render,D
import numpy as np, json, csv
from PIL import Image
import torch
for c in 'abcdefghijklmnopqrstuvwxyz':texture(c)
a=render('onxb',torch.zeros(1,4,4,device=D),8,True)
assert (a[0]>.5).any(2).sum(1).tolist()[:3]==[30]*3
for group in ['original40','rounded_control']:
    root=ROOT/'results'/group
    rows=list(csv.DictReader((root/'scores.csv').open()))
    assert len(rows)==len({(r['word'],r['file']) for r in rows})==40
    for r in rows:
        name=ROOT/'reference40'/r['word']/r['file']
        y=np.array(Image.open(name))[:,:,0]>128
        for d in [4,5]:
            f=root/f'{d}d'/r['word']/r['file']
            v=np.array(Image.open(f))[:,:,0]>128
            assert abs((v&y).sum()/(v|y).sum()-float(r[f'IoU_{d}']))<1e-10
            j=json.loads(f.with_suffix('.json').read_text())
            assert np.array(j['values']).shape==(4,d)
            if d==4:
                m=np.array(j['H_pixels'])[:,:2,:2]
                assert np.allclose(m[:,0,0],m[:,1,1],atol=2e-6)
                assert np.allclose(m[:,0,1],-m[:,1,0],atol=2e-6)
    print('Verified',group)
