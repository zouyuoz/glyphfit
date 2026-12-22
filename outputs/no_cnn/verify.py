from test_iou import *
names,ims,y=read(sys.argv[1])
for method in ['calibrated','four','five','affine']:
    d=np.load('runs/'+method+'.npz')
    assert list(d['names'])==names
    for i,name in enumerate(names):
        alpha=np.asarray(Image.open(Path(method)/name))[:,:,0]>128
        target=np.asarray(ims[i])[:,:,0]>128
        score=(alpha&target).sum()/(alpha|target).sum()
        assert abs(score-d['iou'][i])<1e-6
        if method=='five':
            z=t.tensor(d['z'][i:i+1],device=D)
            H=hp(z)[0];H=H/H[:,2:3,2:3]
            vals=z[0,:,:5]*z.new_tensor([5,5,.26,.12,.08])
            (Path(method)/name).with_suffix('.json').write_text(json.dumps(dict(word=name[:4],IoU=score,columns=['tx_px','ty_px','rotation_rad','log_scale','half_log_aspect'],values=vals.tolist(),H_pixels=H.tolist()),indent=2))
    print('verified',method)
