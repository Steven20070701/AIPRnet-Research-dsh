import sys, os, glob, json, random
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from mininn import HideNet, psnr
from PIL import Image
from scipy.stats import kendalltau
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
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
S=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),10,96,11)
C=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),60,96,33)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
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
Rt=Res(); Rt.load_state_dict(torch.load(os.path.join(OUT,'restorer_v2.pt'))['R']); Rt.eval()
Rp=Res(); Rp.load_state_dict(torch.load(os.path.join(OUT,'restorer_proxy.pt'))['R']); Rp.eval()

NS,NC=S.shape[0],C.shape[0]
B=np.zeros((NS,NC)); Pp=np.zeros((NS,NC)); T=np.zeros((NS,NC))
with torch.no_grad():
    for i in range(NS):
        s=S[i:i+1]
        sn=(s+torch.randn(s.shape,generator=torch.Generator().manual_seed(500+i))*25/255.).clamp(0,1)
        sp=sn.expand(NC,-1,-1,-1)
        st,_=inn.hide(sp,C)
        for name,M,R in [('B',B,None),('P',Pp,Rp),('T',T,Rt)]:
            st2=st if R is None else R(st)
            acc=np.zeros(NC)
            for k in range(3):
                rec,_=inn.reveal(st2, torch.randn(NC,3,96,96,generator=torch.Generator().manual_seed(700+i*10+k)))
                acc+=np.array([psnr(rec[j:j+1],s) for j in range(NC)])
            M[i]=acc/3
        print('secret',i,'B %.2f P %.2f T %.2f'%(B[i].mean(),Pp[i].mean(),T[i].mean()),flush=True)
tau_id=float(np.mean([kendalltau(B[i],T[i])[0] for i in range(NS)]))
tau_px=float(np.mean([kendalltau(Pp[i],T[i])[0] for i in range(NS)]))
rng=np.random.RandomState(0)
def trial(M,k=16,reps=40,scorer=None):
    vals=[]
    for _ in range(reps):
        for i in range(NS):
            js=rng.choice(NC,k,replace=False)
            pick=js[np.argmax(scorer[i,js])] if scorer is not None else js[np.argmax(M[i,js])]
            vals.append(M[i,pick])
    return float(np.mean(vals))
res={'mean_identity':round(float(B.mean()),2),'mean_proxy':round(float(Pp.mean()),2),'mean_true':round(float(T.mean()),2),
     'tau_identity_true':round(tau_id,3),'tau_proxy_true':round(tau_px,3),
     'trial16_identity':round(trial(T,16,40,B),2),'trial16_proxy':round(trial(T,16,40,Pp),2),
     'trial16_oracle':round(trial(T,16,40,None),2),'random_true':round(float(T.mean()),2)}
print(json.dumps(res)); json.dump(res, open(os.path.join(OUT,'v2c_proxy.json'),'w'), indent=2)
np.savez(os.path.join(OUT,'v2c_mats.npz'), B=B, P=Pp, T=T)
print('DONE')