import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from mininn import *
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')

def gb(x,k=3):
    w=torch.tensor([[1.,2.,1.]]); w=(w.T@w); w=w/w.sum()
    if k==5:
        w1=torch.tensor([[1.,4.,6.,4.,1.]]); w=(w1.T@w1); w=w/w.sum()
    return F.conv2d(x,w.expand(x.shape[1],1,-1,-1),padding=k//2,groups=x.shape[1])
def unsharp(x,a=1.0): return (x+a*(x-gb(x,3))).clamp(0,1)
def downup(x,f): return F.interpolate(F.avg_pool2d(x,f),size=x.shape[-2:],mode='bicubic',align_corners=False).clamp(0,1)
def median3(x):
    p=F.pad(x,(1,1,1,1),mode='replicate')
    u=F.unfold(p,3,stride=1).reshape(x.shape[0],x.shape[1],9,-1)
    return u.median(dim=2).values.reshape(x.shape)

def load(path):
    ck=torch.load(path); net=HideNet(8,32); net.load_state_dict(ck['net']); net.eval(); return net, ck

def evaluate(net, secret, cover):
    g=lambda s: torch.Generator().manual_seed(s)
    out={}
    with torch.no_grad():
        st,_=net.hide(secret,cover)
        s0,_=net.reveal(st, torch.randn(secret.shape,generator=g(5)))
    base_st, base_se = psnr(st,cover), psnr(s0,secret)
    out['baseline']={'stego':round(base_st,2),'secret':round(base_se,2)}
    # 扰动传导
    sw=[]
    for sig in [2,4,8]:
        gg=torch.Generator().manual_seed(100+sig)
        with torch.no_grad():
            stp=st+torch.randn(st.shape,generator=gg)*sig/255.
            sp,_=net.reveal(stp, torch.randn(secret.shape,generator=gg))
        ds=base_st-psnr(stp,cover); dv=base_se-psnr(sp,secret)
        sw.append({'sigma':sig,'d_stego':round(ds,3),'d_secret':round(dv,2),'gain':round(dv/ds,1) if ds>1e-3 else None})
    out['sweep']=sw
    # 退化转移
    degs={'noise20':(secret+torch.randn(secret.shape,generator=g(1))*20/255.).clamp(0,1),
          'blur3':gb(secret,3), 'down2':downup(secret,2)}
    ops={'noise20':{'median3':lambda x:median3(x),'gauss3':lambda x:gb(x,3),'gauss5':lambda x:gb(x,5)},
         'blur3':{'unsharp05':lambda x:unsharp(x,0.5),'unsharp10':lambda x:unsharp(x,1.0)},
         'down2':{'unsharp05':lambda x:unsharp(x,0.5),'unsharp10':lambda x:unsharp(x,1.0),'downup2':lambda x:downup(x,2)}}
    tr={}
    for dn, sd in degs.items():
        with torch.no_grad():
            st,_=net.hide(sd,cover)
            p0=psnr(net.reveal(st, torch.randn(secret.shape,generator=g(5)))[0], secret)
        row={'degraded_psnr':round(psnr(sd,secret),2),'stego':round(psnr(st,cover),2),'before':round(p0,2),'ops':{}}
        for on,fn in ops[dn].items():
            with torch.no_grad():
                p1=psnr(net.reveal(fn(st), torch.randn(secret.shape,generator=g(5)))[0], secret)
            row['ops'][on]={'after':round(p1,2),'delta':round(p1-p0,2)}
        tr[dn]=row
    out['transfer']=tr
    return out

res={}
for name in ['base','robust']:
    p=os.path.join(OUT, 'ckpt.pt' if name=='base' else 'ckpt_robust.pt')
    if not os.path.exists(p): print('missing', p); continue
    net, ck = load(p)
    res[name]=evaluate(net, ck['secret'], ck['cover'])
    print(name, json.dumps(res[name], ensure_ascii=False))
json.dump(res, open(os.path.join(OUT,'ab_compare.json'),'w'), indent=2, ensure_ascii=False)
print('DONE')