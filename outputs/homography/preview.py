from geometry import *
import csv
def tile(h,size=128):
    im=Image.new('RGB',(size,size),'#122038')
    pen=ImageDraw.Draw(im)
    p=((project(h[None],grid(9,h))[0].reshape(9,9,2)*.305+.5)*size).numpy()
    for a in [p,p.transpose(1,0,2)]:
        for j,line in enumerate(a):
            pen.line(list(map(tuple,line)),fill='#ffca65' if j in [0,8] else '#91cefe',width=2 if j in [0,8] else 1)
    return im
def canvas(w,h):
    im=Image.new('RGB',(w,h),'#f2f6fa')
    def title(x,y,s,n=17):
        ImageDraw.Draw(im).text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',n),fill='#122038')
    return im,title
if __name__=='__main__':
    bank=glyphs()
    x,h,idx,z=sample(bank,26,t.Generator().manual_seed(123),ordered=True)
    np.savez('samples.npz',source=x[:,0].numpy(),target=x[:,1].numpy(),character=np.array(list('abcdefghijklmnopqrstuvwxyz')),H_gt=h.numpy(),**{k:v.numpy() for k,v in labels(h).items()})
    im,label=canvas(1248,1320)
    label(20,13,'Spicy Rice   /   Source  ·  Target  ·  Ground truth grid',25)
    for j in range(26):
        a,b=16+410*(j%3),60+139*(j//3)
        for k,img in enumerate([rgb(x[j,0]),rgb(x[j,1]),tile(h[j])]): im.paste(img,(a+k*131,b))
    im.save('samples.png')
    modes=[['h11 - 1','h12','h13','h21','h22 - 1','h23','h31','h32'],
           [c+'  '+d for c in ['TL','TR','BR','BL'] for d in ['x','y']],
           ['Shift x','Shift y','Angle (rad)','Log scale','Log aspect','Shear','Perspective x','Perspective y'],
           ['Shift x','Shift y','Rotation','Scale','Aspect','Shear','Trapezoid x','Trapezoid y']]
    for j,m in enumerate(names):
        im,label=canvas(1010,1210)
        label(18,14,m,26)
        for k,s in enumerate(['Negative','Identity','Positive']): label(202+278*k,24,s)
        for r,name in enumerate(modes[j]):
            v=[.18,.32,limits[r],.48][j]
            u=t.zeros(3,8)
            u[:,r]=t.tensor([-v,0,v])
            H=decode(m,u)
            imgs=warp(bank[:1].expand(3,-1,-1,-1),H)
            y=66+r*142
            label(18,y+42,name)
            label(18,y+68,f'± {v:.3f}',15)
            for k in range(3):
                im.paste(rgb(imgs[k]),(180+278*k,y))
                im.paste(tile(H[k]),(310+278*k,y))
        im.save(m+'.png')
