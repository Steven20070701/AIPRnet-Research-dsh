import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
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
TR=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),160,96,21)
VA=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),10,96,11)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
for p in inn.parameters(): p.requires_grad_(False)
class Res(nn.Module):
    def __init__(s,c=32):
        super().__init__()
        s.e1=nn.Sequential(nn.Conv2d(3,c,3,1,1),nn.ReLU(True),nn.Conv2d(c,c,3,1,1),nn.ReLU(True))
        s.e2=nn.Sequential(nn.Conv2d(c,c*2,4,2,1),nn.ReLU(True),nn.Conv2d(c*2,c*2,3,1,1),nn.ReLU(True))
        s.e3=nn.Sequential(nn.Conv2d(c*2,c*4,4,2,1),nn.ReLU(True),nn.Conv2d(c*4,c*4,3,1,1),nn.ReLU(True))
        s.d2=nn.Sequential(nn.Conv2d(c*4+c*2,c*2,3,1,1),nn.ReLU(True),nn.Conv2d(c*2,c*2,3,1,1),nn.ReLU(True))
        s.d1=nn.Sequential(nn.Conv2d(c*2+c,c,3,1,1),nn.ReLU(True),nn.Conv2d(c,c,3,1,1),nn.ReLU(True))
        s.out=nn.Conv2d(c,3,3,1,1)
    def forward(s,x):
        x1=s.e1(x); x2=s.e2(x1); x3=s.e3(x2)
        y2=s.d2(torch.cat([F.interpolate(x3,size=x2.shape[-2:],mode='nearest'),x2],1))
        y1=s.d1(torch.cat([F.interpolate(y2,size=x1.shape[-2:],mode='nearest'),x1],1))
        return (x+s.out(y1)).clamp(0,1)
R=Res(32); opt=torch.optim.Adam(R.parameters(),3e-4)
g=torch.Generator().manual_seed(0)
t0=time.time()
for it in range(450):
    idx=torch.randint(0,TR.shape[0],(2,),generator=g)
    s=TR[idx]; c=TR[(idx+37)%TR.shape[0]]
    sn=(s+torch.randn(s.shape,generator=g)*25/255.).clamp(0,1)
    with torch.no_grad():
        st_in,_=inn.hide(sn,c); st_clean,_=inn.hide(s,c)
    z=torch.randn(s.shape,generator=g)
    out=R(st_in); sr,_=inn.reveal(out,z)
    loss=F.mse_loss(sr,s)+0.3*F.mse_loss(out,st_clean)
    opt.zero_grad(); loss.backward(); opt.step()
    if it%150==0: log('iter',it,'loss %.5f'%loss.item(),'%.1fs'%(time.time()-t0))
log('train %.1fs'%(time.time()-t0))
R.eval()
with torch.no_grad():
    s=VA; c=TR[:10]; sn=(s+torch.randn(s.shape,generator=torch.Generator().manual_seed(7))*25/255.).clamp(0,1)
    st,_=inn.hide(sn,c)
    z=torch.randn(s.shape,generator=torch.Generator().manual_seed(9))
    b=psnr(inn.reveal(st,z)[0],s); a=psnr(inn.reveal(R(st),z)[0],s)
log('val before %.2f after %.2f'%(b,a))
torch.save({'R':R.state_dict()}, os.path.join(OUT,'restorer_v2.pt'))
json.dump({'before':b,'after':a}, open(os.path.join(OUT,'restorer_v2.json'),'w'))
log('DONE')