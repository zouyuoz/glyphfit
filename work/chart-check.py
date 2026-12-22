import sys
from pathlib import Path
from PIL import Image
s=Image.new('RGB',(1120,960),'white')
for i,p in enumerate(sorted(Path(sys.argv[1]).glob('0[1-6]*.png'))):
 im=Image.open(p);im.thumbnail((550,312));s.paste(im,((i%2)*560,(i//2)*320))
s.save('/tmp/bcd-check.png')
