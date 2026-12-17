import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from mininn import HideNet, psnr, dwt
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
TR=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),200,128,21)
VA=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),20,128,11)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.train()

class Gen(nn.Module):
    def __init__(s):
        super().__init__()
        s.net=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(True),nn.Conv2d(32,64,4,2,1),nn.ReLU(True),
            nn.Conv2d(64,64,3,1,1),nn.ReLU(True),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(True),
            nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def forward(s,x): return s.net(x)
G=Gen()
opt=torch.optim.Adam([{'params':G.parameters(),'lr':2e-4},{'params':inn.parameters(),'lr':3e-5}])
g=torch.Generator().manual_seed(0)
tgt_mean=TR.mean(dim=(0,2,3)); tgt_std=TR.std(dim=(0,2,3))
t0=time.time()
for it in range(600):
    idx=torch.randint(0,TR.shape[0],(4,),generator=g)
    s=TR[idx]
    c=G(s)
    st,r=inn.hide(s,c)
    z=torch.randn(s.shape,generator=g)
    sr,_=inn.reveal(st,z)
    # 保持原始隐藏能力（防止塌缩）
    c0=TR[(idx+53)%TR.shape[0]]
    st0,_=inn.hide(s,c0)
    sr0,_=inn.reveal(st0,torch.randn(s.shape,generator=g))
    loss=(1.0*F.mse_loss(sr,s)+4.0*F.mse_loss(st,c)+2.0*F.mse_loss(c.mean(dim=(0,2,3)),tgt_mean)
          +2.0*F.mse_loss(c.std(dim=(0,2,3)),tgt_std)+1.0*F.mse_loss(st0,c0)+1.0*F.mse_loss(sr0,s))
    opt.zero_grad(); loss.backward(); opt.step()
    if it%100==0: log('iter',it,'loss %.4f'%loss.item())
log('train %.1fs'%(time.time()-t0))
G.eval(); inn.eval()
with torch.no_grad():
    c=G(VA); st,r=inn.hide(VA,c)
    recs=[psnr(inn.reveal(st,torch.randn(VA.shape,generator=g))[0],VA) for _ in range(5)]
    hh=dwt(c)[:,9:12].pow(2).mean().item()
    edge=(c[...,:,1:]-c[...,:,:-1]).abs().mean().item()+(c[...,1:,:]-c[...,:-1,:]).abs().mean().item()
    # 原始能力（随机真载体）
    c0=TR[:20]; st0,_=inn.hide(VA,c0)
    base=psnr(inn.reveal(st0,torch.randn(VA.shape,generator=g))[0],VA)
res={'gen_stego_cover':round(psnr(st,c),2),'gen_secret':round(float(np.mean(recs)),2),
     'gen_hh':round(hh,5),'gen_edge':round(edge,4),'base_random_cover':round(base,2)}
log(json.dumps(res))
json.dump(res, open(os.path.join(OUT,'gen_joint.json'),'w'), indent=2)
log('DONE')