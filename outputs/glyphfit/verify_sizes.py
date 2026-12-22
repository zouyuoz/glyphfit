"""Reproduce the width-rule search, then evaluate the held-out words."""
from collections import defaultdict
import csv
import numpy as np
from generate import ROOT, font_sizes, word_width

levels = defaultdict(list)
with (ROOT/'distribution_latest/levels.csv').open() as f:
    for row in csv.DictReader(f):
        levels[row['word']].append(round(int(row['em_px'])*.75))
hold = set(sorted(levels)[::5])
train = sorted(set(levels)-hold)
width = np.array([word_width(w) for w in train])[:,None]
observed = np.array([levels[w] for w in train])
# For floor(A * rank / (width - gap)), intersect all permitted A intervals.
for start in range(20,36):
    for gap in range(16):
        factors = (width-gap)/np.arange(start,start+7)
        lo, hi = (observed*factors).max(), ((observed+1)*factors).min()
        if lo < hi:
            print('first rank, gap, compatible A interval',start,gap,lo,hi)
out = ROOT/'size_study'
out.mkdir(exist_ok=True)
with (out/'comparison.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['word','split','width_30pt','observed_pt','predicted_pt','matches'])
    for w in sorted(levels):
        pred = list(font_sizes(w))
        writer.writerow([w,'validation' if w in hold else 'development',word_width(w),levels[w],pred,pred==levels[w]])
for group in (train,hold):
    print(len(group), 'words, exact matches',sum(levels[w]==list(font_sizes(w)) for w in group))
print('new widths',set(map(word_width,hold))-set(map(word_width,train)))
assert len(levels)==99 and all(levels[w]==list(font_sizes(w)) for w in levels)

# Replay the previously recovered parameters, including the documented wqji correction.
import json
from PIL import Image
from gd_spacing import origins, render
folder=ROOT/'generator_results/20261220-010039-280775-gd'
diag=json.loads((folder/'diagnostic.json').read_text())
matches=0
with (folder/'scores.csv').open() as f:
    for row in csv.DictReader(f):
        w,file=row['word'],row['file']
        pt=[[int(a),round(em*.75)] for a,em in json.loads(row['gd_angle_em'])]
        if (w,file)==(diag['word'],diag['file']):
            pt=diag['angle_pt']
        assert all(s in font_sizes(w) and -10<=a<=10 for a,s in pt)
        values=[(a,4*s/3) for a,s in pt]
        pred=render(w,values,origins(w,values))
        with Image.open(ROOT/'targets'/w/file) as im:
            matches+=int(np.array_equal(pred,np.asarray(im.convert('RGB'))))
print('RGB-identical replay',matches)
assert matches==1871
