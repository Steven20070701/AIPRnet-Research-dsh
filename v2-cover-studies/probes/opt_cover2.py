import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn.functional as F
from mininn import HideNet, psnr
from PIL import Image
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
def log(*a): print(*a, flush=True)
def crops(files,n,size,seed):
    rng=random.Random(seed); rng.shuffle(files); out=[]
    for p in files[:n]:
        im=Image.open(p).convert('RGB'); w,h=im.size
        if w<size or h<size:
            im=im.resize((max(size,w),max(size,h)), Image.BICUBIC); w,h=im.size
        x=rng.randint(0,w-size); y=rng.randint(0,h-size)
        out.append(torch.from_numpy(np.asarray(im.crop((x,y,x+size,y+size))).astype(np.float32)/255.).permute(2,0,1))
    return torch.stack(out)

DIV=r'D:\research\CV\智库数据集\DIV2K_train_HR'; VAL=r'D:\research\CV\智库数据集\DIV2K_valid_HR'
POOL=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),240,128,12)
S=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),12,128,11)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
for p in inn.parameters(): p.requires_grad_(False)

g=torch.Generator().manual_seed(5)
out={'fixed_z_same':[], 'fixed_z_new':[], 'rand_z_same':[], 'stego_psnr':[]}
for i in range(12):
    s=S[i:i+1]
    j=torch.randint(0,POOL.shape[0],(1,),generator=g).item(); base=POOL[j:j+1]
    z=torch.randn(s.shape, generator=g)
    delta=torch.zeros_like(base).requires_grad_(True)
    opt=torch.optim.Adam([delta], lr=0.02)
    for it in range(150):
        c=(base+delta).clamp(0,1)
        st,_=inn.hide(s,c)
        sr,_=inn.reveal(st,z)
        loss=F.mse_loss(sr,s)+0.15*delta.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): delta.clamp_(-0.15,0.15)
    c=(base+delta).clamp(0,1)
    with torch.no_grad():
        st,_=inn.hide(s,c)
        a=psnr(inn.reveal(st,z)[0], s)
        b=float(np.mean([psnr(inn.reveal(st,torch.randn(s.shape,generator=g))[0], s) for _ in range(5)]))
    out['fixed_z_same'].append(a); out['fixed_z_new'].append(b)
    out['stego_psnr'].append(psnr(st,c))
res={k:round(float(np.mean(v)),2) for k,v in out.items()}
log(json.dumps(res))
json.dump(res, open(os.path.join(OUT,'opt_cover_fixedz.json'),'w'), indent=2)
log('DONE')