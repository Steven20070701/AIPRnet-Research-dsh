import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from mininn import psnr, dwt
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

DIV=r'D:\research\CV\智库数据集\DIV2K_train_HR'; VAL=r'D:\research\CV\智库数据集\DIV2K_valid_HR'
TR=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),200,128,21)
VA=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),30,128,11)

class AE(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(True),nn.Conv2d(32,64,4,2,1),nn.ReLU(True),
                            nn.Conv2d(64,64,3,1,1),nn.ReLU(True))
        s.dec=nn.Sequential(nn.Conv2d(64,64,3,1,1),nn.ReLU(True),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(True),
                            nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def forward(s,x): return s.dec(s.enc(x))

m=AE(); opt=torch.optim.Adam(m.parameters(),2e-4)
g=torch.Generator().manual_seed(0)
t0=time.time()
for it in range(700):
    idx=torch.randint(0,TR.shape[0],(4,),generator=g)
    s=TR[idx]
    st=m(s); sr=m(st)
    loss=F.mse_loss(sr,s)+2.0*F.mse_loss(st,s)
    opt.zero_grad(); loss.backward(); opt.step()
    if it%200==0: log('iter',it,'loss %.4f'%loss.item())
log('train %.1fs'%(time.time()-t0))
m.eval()
with torch.no_grad():
    st=m(VA); sr=m(st); st2=m(sr)
    rec=psnr(sr,VA)
    st2_rec=psnr(m(st2),VA)
    def stat(x):
        return {'edge':float((x[...,:,1:]-x[...,:,:-1]).abs().mean()+(x[...,1:,:]-x[...,:-1,:]).abs().mean()),
                'hh':float(dwt(x)[:,9:12].pow(2).mean()),'std':float(x.std(dim=(2,3)).mean())}
    a=stat(VA); b=stat(st)
    log('AE round-trip %.2f  double %.2f' % (rec, st2_rec))
    log('natural', a); log('stego  ', b)
    json.dump({'round_trip':rec,'double':st2_rec,'natural':a,'stego':b}, open(os.path.join(OUT,'ae_eval.json'),'w'))
log('DONE')