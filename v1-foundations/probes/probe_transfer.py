import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from mininn import *
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
ck=torch.load(os.path.join(OUT,'ckpt.pt'))
net=HideNet(8,32); net.load_state_dict(ck['net']); net.eval()
secret, cover = ck['secret'], ck['cover']
g=lambda s: torch.Generator().manual_seed(s)

def gb(x,k=3):
    w=torch.tensor([[1.,2.,1.]]); w=(w.T@w); w=w/w.sum()
    if k==5:
        w1=torch.tensor([[1.,4.,6.,4.,1.]]); w=(w1.T@w1); w=w/w.sum()
    return F.conv2d(x,w.expand(x.shape[1],1,-1,-1),padding=k//2,groups=x.shape[1])
def unsharp(x,a=1.0):
    return (x + a*(x-gb(x,3))).clamp(0,1)
def downup(x,f):
    return F.interpolate(F.avg_pool2d(x,f),size=x.shape[-2:],mode='bicubic',align_corners=False).clamp(0,1)
def median3(x):
    p=F.pad(x,(1,1,1,1),mode='replicate')
    u=F.unfold(p,3,stride=1).reshape(x.shape[0],x.shape[1],9,-1)
    return u.median(dim=2).values.reshape(x.shape)

def rec(st):
    with torch.no_grad():
        s,_=net.reveal(st, torch.randn(secret.shape, generator=g(5)))
    return s

cases = {}
# 噪声退化
sn = (secret + torch.randn(secret.shape, generator=g(1))*20/255.).clamp(0,1)
# 模糊退化
sb = gb(secret,3)
# 低分辨率退化
sl = downup(secret,2)

for name, s_deg, ops in [
    ('noise20', sn, {'median3': lambda x: median3(x), 'gauss3': lambda x: gb(x,3), 'gauss5': lambda x: gb(x,5)}),
    ('blur3',  sb, {'unsharp0.5': lambda x: unsharp(x,0.5), 'unsharp1.0': lambda x: unsharp(x,1.0)}),
    ('down2',  sl, {'unsharp0.5': lambda x: unsharp(x,0.5), 'unsharp1.0': lambda x: unsharp(x,1.0), 'downup2': lambda x: downup(x,2)}),
]:
    with torch.no_grad():
        st,_=net.hide(s_deg, cover)
    p0 = psnr(rec(st), secret)
    row={'degraded_secret_psnr': round(psnr(s_deg, secret),2), 'stego_psnr': round(psnr(st,cover),2),
         'recovered_before': round(p0,2), 'ops':{}}
    for on, fn in ops.items():
        p1 = psnr(rec(fn(st)), secret)
        row['ops'][on] = {'recovered_after': round(p1,2), 'delta': round(p1-p0,2)}
    cases[name]=row
    print(name, json.dumps(row, ensure_ascii=False))
json.dump(cases, open(os.path.join(OUT,'probe_transfer.json'),'w'), indent=2, ensure_ascii=False)
print('DONE')