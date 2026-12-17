import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from mininn import *
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
def log(*a): print(*a, flush=True)

def gb(x,k=3):
    w=torch.tensor([[1.,2.,1.]]); w=(w.T@w); w=w/w.sum()
    if k==5:
        w1=torch.tensor([[1.,4.,6.,4.,1.]]); w=(w1.T@w1); w=w/w.sum()
    return F.conv2d(x,w.expand(x.shape[1],1,-1,-1),padding=k//2,groups=x.shape[1])
def downup(x,f):
    return F.interpolate(F.avg_pool2d(x,f),size=x.shape[-2:],mode='bicubic',align_corners=False).clamp(0,1)

WALL=r'C:\Windows\Web\Wallpaper'
paths=[]
for root,dirs,files in os.walk(WALL):
    for f in sorted(files):
        p=os.path.join(root,f)
        if f.lower().endswith(('.jpg','.png')) and os.path.getsize(p)>200*1024: paths.append(p)
imgs=load_images(paths[:20], size=112)
torch.manual_seed(1); perm=torch.randperm(len(imgs))
pool,test=imgs[perm[:16]],imgs[perm[16:20]]
secret_tr,cover_tr=pool[:8],pool[8:16]

set_seed(0)
net=HideNet(8,32); opt=torch.optim.Adam(net.parameters(), lr=1.5e-3)
g=torch.Generator().manual_seed(0)
t0=time.time()
for it in range(800):
    idx=torch.randint(0,8,(4,), generator=g)
    s,c=secret_tr[idx],cover_tr[idx]
    # 1) 秘密图退化（模拟去噪/去模糊/超分三类输入）
    u=torch.rand(1,generator=g).item()
    if u<0.40:
        sig=torch.rand(1,generator=g).item()*25
        s=(s+torch.randn(s.shape,generator=g)*sig/255.).clamp(0,1)
    elif u<0.70: s=gb(s,3)
    elif u<0.85: s=downup(s,2)
    stego,r=net.hide(s,c)
    z=torch.randn(s.shape,generator=g)
    s_rec,c_rec=net.reveal(stego,z)
    # 2) 载体域扰动（模拟传输/处理误差，训练鲁棒解码）
    v=torch.rand(1,generator=g).item()
    if v<0.45:
        st_a=stego+torch.randn(stego.shape,generator=g)*(torch.rand(1,generator=g).item()*10/255.)
    elif v<0.75: st_a=gb(stego,3)
    else: st_a=stego
    s_rec_a,_=net.reveal(st_a,z)
    l_vis=F.mse_loss(stego,c)
    l_inv=F.mse_loss(s_rec,s)+0.3*F.mse_loss(c_rec,c)+0.7*F.mse_loss(s_rec_a,s)
    l_lat=r.mean().pow(2)+(r.std()-1).pow(2)
    loss=6.0*l_vis+8.0*l_inv+0.5*l_lat
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),5.0); opt.step()
    if it%100==0: log('iter',it,'loss',round(loss.item(),4),'vis',round(l_vis.item(),4),'inv',round(l_inv.item(),4))
log('train %.1fs'%(time.time()-t0))
net.eval()
with torch.no_grad():
    st,r=net.hide(test,cover_tr[:4])
    s_rec,_=net.reveal(st,torch.randn(test.shape,generator=g))
base={'psnr_stego_cover':round(psnr(st,cover_tr[:4]),2),'psnr_secret_rec':round(psnr(s_rec,test),2),'reversibility_psnr':round(psnr(net.reveal(st,r)[0],test),2)}
log('baseline',base)
torch.save({'net':net.state_dict(),'secret':test,'cover':cover_tr[:4],'stego':st}, os.path.join(OUT,'ckpt_robust.pt'))
json.dump(base, open(os.path.join(OUT,'baseline_robust.json'),'w'))
log('DONE')