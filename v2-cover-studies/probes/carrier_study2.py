import sys, os, glob, json, random
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch, torch.nn.functional as F
from mininn import HideNet, dwt, psnr
from data import load_rgb, random_crop
from PIL import Image
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')

DIV = r'D:\research\CV\智库数据集\DIV2K_train_HR'
VAL = r'D:\research\CV\智库数据集\DIV2K_valid_HR'
IMN = r'D:\research\CV\智库数据集\ImageNet_train'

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

S = crops(sorted(glob.glob(os.path.join(VAL,'*.png'))), 30, 128, 11)
C1 = crops(sorted(glob.glob(os.path.join(DIV,'*.png'))), 160, 128, 12)
C2 = crops(sorted(glob.glob(os.path.join(IMN,'*.png'))), 80, 128, 13)
C = torch.cat([C1, C2], 0)
pool = np.array([0]*160 + [1]*80)
print('secrets', S.shape, 'covers', C.shape)

ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
net=HideNet(10,40); net.load_state_dict(ck['net']); net.eval()

def entropy(x):
    h = torch.histc(x, bins=32, min=0, max=1); h = h/h.sum()
    return float(-(h[h>0]*h[h>0].log()).sum())

def feats(s, c):
    ds, dc = dwt(s), dwt(c)
    LLd = ((dc[:,0:3]-ds[:,0:3])**2).mean(dim=(1,2,3))
    LLc = F.cosine_similarity(dc[:,0:3].flatten(1), ds[:,0:3].flatten(1), dim=1)
    midE = (dc[:,3:6]**2 + dc[:,6:9]**2).mean(dim=(1,2,3))
    midC = F.cosine_similarity(torch.cat([dc[:,3:6],dc[:,6:9]],1).flatten(1),
                               torch.cat([ds[:,3:6],ds[:,6:9]],1).flatten(1), dim=1)
    hhE = (dc[:,9:12]**2).mean(dim=(1,2,3))
    edge = (c[...,:,1:]-c[...,:,:-1]).abs().mean(dim=(1,2,3)) + (c[...,1:,:]-c[...,:-1,:]).abs().mean(dim=(1,2,3))
    col = ((c.mean(dim=(2,3))-s.mean(dim=(2,3)))**2).sum(1)
    hf = (midE+hhE)/(dc[:,0:3].pow(2).mean(dim=(1,2,3))+1e-6)
    bright = (c.mean(dim=(1,2,3))-s.mean(dim=(1,2,3))).abs()
    std = c.std(dim=(2,3)).mean(1)
    return torch.stack([LLd, LLc, midE, midC, hhE, edge, col, hf, bright, std], 1)

names=['LL_dist','LL_corr','mid_energy','mid_corr','HH_energy','edge','color_dist','hf_ratio','bright_diff','std']
g=torch.Generator().manual_seed(3)
P=[]; Fe=[]
with torch.no_grad():
    for i in range(S.shape[0]):
        s = S[i:i+1].expand(C.shape[0],-1,-1,-1)
        st,_ = net.hide(s, C)
        rec,_ = net.reveal(st, torch.randn(C.shape, generator=g))
        P.append([psnr(rec[j:j+1], S[i:i+1]) for j in range(C.shape[0])])
        Fe.append(feats(s, C).numpy())
        if i%10==0: print('secret', i, flush=True)
P=np.array(P); Fe=np.array(Fe)
print('P', P.shape, 'mean %.2f std %.2f' % (P.mean(), P.std()))
np.savez(os.path.join(OUT,'carrier2.npz'), P=P, F=Fe, pool=pool, names=np.array(names))
print('DONE')