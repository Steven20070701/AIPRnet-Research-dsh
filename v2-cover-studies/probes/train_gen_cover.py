import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from mininn import HideNet, psnr, dwt
from PIL import Image
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
def log(*a): print(*a, flush=True)

def crops(files, n, size, seed):
    rng=random.Random(seed); rng.shuffle(files)
    out=[]
    for p in files[:n]:
        im=Image.open(p).convert('RGB'); w,h=im.size
        if w<size or h<size:
            im=im.resize((max(size,w),max(size,h)), Image.BICUBIC); w,h=im.size
        x=rng.randint(0,w-size); y=rng.randint(0,h-size)
        out.append(torch.from_numpy(np.asarray(im.crop((x,y,x+size,y+size))).astype(np.float32)/255.).permute(2,0,1))
    return torch.stack(out)

DIV = r'D:\research\CV\智库数据集\DIV2K_train_HR'
VAL = r'D:\research\CV\智库数据集\DIV2K_valid_HR'
TR = crops(sorted(glob.glob(os.path.join(DIV,'*.png'))), 200, 128, 21)
VA = crops(sorted(glob.glob(os.path.join(VAL,'*.png'))), 30, 128, 11)

ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
for p in inn.parameters(): p.requires_grad_(False)

class Gen(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(
            nn.Conv2d(3,32,4,2,1), nn.ReLU(True),
            nn.Conv2d(32,64,4,2,1), nn.ReLU(True),
            nn.Conv2d(64,64,3,1,1), nn.ReLU(True),
            nn.ConvTranspose2d(64,32,4,2,1), nn.ReLU(True),
            nn.ConvTranspose2d(32,3,4,2,1), nn.Sigmoid())
    def forward(s,x): return s.net(x)

G=Gen(); opt=torch.optim.Adam(G.parameters(), 2e-4)
g=torch.Generator().manual_seed(0)
tgt_mean = TR.mean(dim=(0,2,3)); tgt_std = TR.std(dim=(0,2,3))
t0=time.time()
for it in range(700):
    idx=torch.randint(0,TR.shape[0],(4,),generator=g)
    s=TR[idx]
    c=G(s)
    st,r=inn.hide(s,c)
    z=torch.randn(s.shape,generator=g)
    sr,_=inn.reveal(st,z)
    l_rec=F.mse_loss(sr,s)
    l_vis=F.mse_loss(st,c)
    l_stat=F.mse_loss(c.mean(dim=(0,2,3)),tgt_mean)+F.mse_loss(c.std(dim=(0,2,3)),tgt_std)
    loss=1.0*l_rec+4.0*l_vis+2.0*l_stat
    opt.zero_grad(); loss.backward(); opt.step()
    if it%100==0: log('iter',it,'loss %.4f rec %.4f vis %.4f stat %.4f'%(loss.item(),l_rec.item(),l_vis.item(),l_stat.item()))
log('train %.1fs'%(time.time()-t0))

G.eval(); inn.eval()
with torch.no_grad():
    c=G(VA); st,r=inn.hide(VA,c)
    recs=[psnr(inn.reveal(st,torch.randn(VA.shape,generator=g))[0],VA) for _ in range(5)]
    exact=psnr(inn.reveal(st,r)[0],VA)
    hh=dwt(c)[:,9:12].pow(2).mean().item()
    edge=(c[...,:,1:]-c[...,:,:-1]).abs().mean().item()+(c[...,1:,:]-c[...,:-1,:]).abs().mean().item()
log('GEN  stego/cover %.2f  secret(mean of 5z) %.2f  exact %.2f  HH %.5f edge %.4f'%(
    psnr(st,c), float(np.mean(recs)), exact, hh, edge))
torch.save({'G':G.state_dict()}, os.path.join(OUT,'gen_cover.pt'))
json.dump({'stego_cover':psnr(st,c),'secret_5z':float(np.mean(recs)),'exact':exact,'hh':hh,'edge':edge},
          open(os.path.join(OUT,'gen_eval.json'),'w'))
log('DONE')