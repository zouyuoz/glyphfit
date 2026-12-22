from refine import *
p.templates=bank()
words=['baxo','moon','iiii','wavy','jazz']
a,b,y,z,idx=batch(len(words),generator(703),words)
u,v,params=estimate(load_net('pixel_17'),a,y)
canvas=Image.new('RGB',(1024,1050),'#eff4fb')
pen=ImageDraw.Draw(canvas)
def title(x,y,s,n=19):
    pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',n),fill='#132c49')
def paste(im,x,y):
    canvas.paste(im.resize((184,184),Image.Resampling.NEAREST),(x,y))
for j,name in enumerate(['Source','Target','CNN','CNN + 30 steps','Absolute error']):
    title(19+201*j,14,name)
for i,word in enumerate(words):
    for j,img in enumerate([compose(a),y,u,v,(v-y).abs()]):
        pic=rgb(img[i]) if j!=4 else Image.fromarray((255*img[i,0].cpu().numpy()).astype('uint8'))
        paste(pic,19+201*j,51+i*199)
        if i==0: pic.save(['source','target','cnn','refined','diff'][j]+'.png')
canvas.save('examples.png')
strip=Image.new('RGB',(1024,447),'#eff4fb')
canvas=strip
pen=ImageDraw.Draw(canvas)
for j,s in enumerate(['1   b','2   a','3   x','4   o','Composite']):
    title(19+201*j,10,s)
    for i,layer in enumerate([a,b]):
        paste(rgb(layer[0,j] if j<4 else compose(layer)[0]),19+201*j,44+201*i)
strip.save('layers.png')
np.savez('examples.npz',words=words,source=a.cpu().numpy(),target=y.cpu().numpy(),target_layers=b.cpu().numpy(),true_z=z.cpu().numpy(),refined_z=params.cpu().numpy())
