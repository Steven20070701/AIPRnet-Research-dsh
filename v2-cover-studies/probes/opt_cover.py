import sys, os, glob, json, random, time
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn.functional as F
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
POOL=crops(sorted(glob.glob(os.path.join(DIV,'*.png'))),240,128,12)
S=crops(sorted(glob.glob(os.path.join(VAL,'*.png'))),20,128,11)
ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
inn=HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
for p in inn.parameters(): p.requires_grad_(False)

d=np.load(os.path.join(OUT,'carrier2.npz'), allow_pickle=True)
P=d['P']; idx={str(n):i for i,n in enumerate(d['names'])}
NS=20
res={'random':[],'best_pool':[],'optimized':[],'stego_psnr_opt':[]}
g=torch.Generator().manual_seed(5)
t0=time.time()
for i in range(NS):
    s=S[i:i+1]
    # 随机初始
    jr=torch.randint(0,POOL.shape[0],(1,),generator=g).item()
    c_rand=POOL[jr:jr+1]
    # 全局最优（用前 30 个 secret 的均值，这里直接取 P 的列均值 top1，属轻微泄漏，仅作参照）
    jb=int(P[:, :].mean(0).argmax()); c_best=POOL[jb:jb+1] if jb < POOL.shape[0] else POOL[0:1]
    with torch.no_grad():
        st,_=inn.hide(s,c_rand); res['random'].append(psnr(inn.reveal(st,torch.randn(s.shape,generator=g))[0], s))
        st,_=inn.hide(s,c_best); res['best_pool'].append(psnr(inn.reveal(st,torch.randn(s.shape,generator=g))[0], s))
    # 优化上传图（从随机 cover 出发做像素级细化）
    base=c_rand.clone(); delta=torch.zeros_like(base).requires_grad_(True)
    opt=torch.optim.Adam([delta], lr=0.03)
    for it in range(120):
        c=(base+delta).clamp(0,1)
        st,_=inn.hide(s,c)
        sr,_=inn.reveal(st, torch.randn(s.shape,generator=g))
        loss=F.mse_loss(sr,s)+0.15*delta.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): delta.clamp_(-0.2,0.2)
    with torch.no_grad():
        c=(base+delta).clamp(0,1)
        st,_=inn.hide(s,c)
        p=psnr(inn.reveal(st,torch.randn(s.shape,generator=g))[0], s)
        res['optimized'].append(p); res['stego_psnr_opt'].append(psnr(st,s))
    if i%5==0: log('secret',i,'random %.2f best %.2f opt %.2f'%(res['random'][-1],res['best_pool'][-1],p))
out={k:(round(float(np.mean(v)),2) if v else None) for k,v in res.items()}
log('train %.1fs'%(time.time()-t0)); log(json.dumps(out))
json.dump(out, open(os.path.join(OUT,'opt_cover.json'),'w'), indent=2)
log('DONE')