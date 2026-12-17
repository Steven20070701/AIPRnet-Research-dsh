import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from mininn import HideNet, psnr
from PIL import Image
from scipy.stats import kendalltau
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
TR=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),160,128,21)
VA=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),10,128,11)
COV=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),60,128,33)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
for p in inn.parameters(): p.requires_grad_(False)

class Res(nn.Module):
    def __init__(s,c=48):
        super().__init__()
        s.e1=nn.Sequential(nn.Conv2d(3,c,3,1,1),nn.ReLU(True))
        s.e2=nn.Sequential(nn.Conv2d(c,c*2,4,2,1),nn.ReLU(True),nn.Conv2d(c*2,c*2,3,1,1),nn.ReLU(True))
        s.e3=nn.Sequential(nn.Conv2d(c*2,c*4,4,2,1),nn.ReLU(True),nn.Conv2d(c*4,c*4,3,1,1),nn.ReLU(True))
        s.d2=nn.Sequential(nn.Conv2d(c*4+c*2,c*2,3,1,1),nn.ReLU(True))
        s.d1=nn.Sequential(nn.Conv2d(c*2+c,c,3,1,1),nn.ReLU(True),nn.Conv2d(c,3,3,1,1))
    def forward(s,x):
        x1=s.e1(x); x2=s.e2(x1); x3=s.e3(x2)
        u2=F.interpolate(x3,size=x2.shape[-2:],mode='nearest')
        y2=s.d2(torch.cat([u2,x2],1))
        u1=F.interpolate(y2,size=x1.shape[-2:],mode='nearest')
        y1=s.d1(torch.cat([u1,x1],1))
        return (x+y1).clamp(0,1)

R=Res(); opt=torch.optim.Adam(R.parameters(),2e-4)
g=torch.Generator().manual_seed(0)
t0=time.time()
for it in range(500):
    idx=torch.randint(0,TR.shape[0],(4,),generator=g)
    s=TR[idx]; s2=TR[(idx+7)%TR.shape[0]]
    sn=(s+torch.randn(s.shape,generator=g)*25/255.).clamp(0,1)
    with torch.no_grad():
        st_in,_=inn.hide(sn,s2)
        st_tgt,_=inn.hide(s,s2)
    out=R(st_in)
    loss=F.mse_loss(out,st_tgt)
    opt.zero_grad(); loss.backward(); opt.step()
    if it%100==0: log('iter',it,'loss %.5f'%loss.item())
log('train %.1fs'%(time.time()-t0))
R.eval()

zfix=torch.Generator().manual_seed(99)
Z=[torch.randn(1,3,128,128,generator=torch.Generator().manual_seed(k)) for k in range(3)]
def eval_secret(i):
    s=VA[i:i+1]; sn=(s+torch.randn(s.shape,generator=torch.Generator().manual_seed(1000+i))*25/255.).clamp(0,1)
    before=[]; after=[]
    with torch.no_grad():
        for j in range(COV.shape[0]):
            c=COV[j:j+1]
            st,_=inn.hide(sn.expand(1,-1,-1,-1),c)
            pb=np.mean([psnr(inn.reveal(st,z)[0],s) for z in Z])
            st2=R(st)
            pa=np.mean([psnr(inn.reveal(st2,z)[0],s) for z in Z])
            before.append(pb); after.append(pa)
    return np.array(before), np.array(after)

B=[];A=[]
for i in range(VA.shape[0]):
    b,a=eval_secret(i); B.append(b); A.append(a)
    if i%3==0: log('secret',i,'before %.2f after %.2f'%(b.mean(),a.mean()))
B=np.array(B); A=np.array(A)
tau=float(np.mean([kendalltau(B[i],A[i])[0] for i in range(B.shape[0])]))
rng=np.random.RandomState(0)
def trial_gain(M,k=16,reps=30,scorer=None):
    vals=[]
    for _ in range(reps):
        for i in range(M.shape[0]):
            js=rng.choice(M.shape[1],k,replace=False)
            pick=js[np.argmax(M[i,js])] if scorer is None else js[np.argmax(scorer[i,js])]
            vals.append(M[i,pick])
    return float(np.mean(vals))
res={'before_mean':round(float(B.mean()),2),'after_mean':round(float(A.mean()),2),
     'delta_restore':round(float(A.mean()-B.mean()),2),'kendall_before_after':round(tau,3),
     'trial16_on_after_using_before':round(trial_gain(A,16,30,scorer=B),2),
     'trial16_oracle_after':round(trial_gain(A,16,30,None),2),
     'random_after':round(float(A.mean()),2)}
log(json.dumps(res))
json.dump(res, open(os.path.join(OUT,'v2b_restore_rank.json'),'w'), indent=2)
log('DONE')