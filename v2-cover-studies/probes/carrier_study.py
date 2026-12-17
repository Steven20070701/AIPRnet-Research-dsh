import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr, kendalltau
from mininn import *
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')

ck=torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
net=HideNet(10,40); net.load_state_dict(ck['net']); net.eval()
d=torch.load(os.path.join(OUT,'div2k_crops.pt'))
S, C = d['val'], d['train']
print('secrets', S.shape, 'covers', C.shape)

def feats(s, c):
    ds, dc = dwt(s), dwt(c)
    LL = ((dc[:,0:3]-ds[:,0:3])**2).mean(dim=(1,2,3))
    LH = (dc[:,3:6]**2).mean(dim=(1,2,3))
    HL = (dc[:,6:9]**2).mean(dim=(1,2,3))
    HH = (dc[:,9:12]**2).mean(dim=(1,2,3))
    mid = LH+HL
    gx = (c[...,:,1:]-c[...,:,:-1]).abs().mean(dim=(1,2,3))
    gy = (c[...,1:,:]-c[...,:-1,:]).abs().mean(dim=(1,2,3))
    edge = gx+gy
    col = ((c.mean(dim=(2,3))-s.mean(dim=(2,3)))**2).sum(1)
    spec = (mid+HH)/(LL+1e-6)
    return torch.stack([LL, mid, HH, edge, col, spec], 1)

g=torch.Generator().manual_seed(7)
psnr_mat=[]; feat_mat=[]
with torch.no_grad():
    for i in range(S.shape[0]):
        s = S[i:i+1].expand(C.shape[0],-1,-1,-1)
        st,_ = net.hide(s, C)
        rec,_ = net.reveal(st, torch.randn(C.shape, generator=g))
        p = torch.tensor([psnr(rec[j:j+1], S[i:i+1]) for j in range(C.shape[0])])
        psnr_mat.append(p.numpy()); feat_mat.append(feats(s, C).numpy())
psnr_mat=np.stack(psnr_mat); feat_mat=np.stack(feat_mat)
print('psnr mat', psnr_mat.shape, 'mean %.2f std %.2f' % (psnr_mat.mean(), psnr_mat.std()))

names=['LL_dist','mid_energy','HH_energy','edge','color_dist','hf_ratio']
rows=[]
for k,nm in enumerate(names):
    rho,_ = spearmanr(feat_mat[:,:,k].ravel(), psnr_mat.ravel())
    # 每个 secret 内部的排序一致性
    taus=[kendalltau(feat_mat[i,:,k], psnr_mat[i,:])[0] for i in range(S.shape[0])]
    rows.append({'feat':nm,'spearman_all':round(float(rho),3),'kendall_within_secret':round(float(np.nanmean(taus)),3)})
print(json.dumps(rows, indent=1))

# 线性打分器（5 折 CV，按 secret 划分）
X = feat_mat.reshape(-1,6); y = psnr_mat.reshape(-1)
X = (X-X.mean(0))/(X.std(0)+1e-8)
idx = np.arange(S.shape[0]); rng=np.random.RandomState(0); rng.shuffle(idx)
folds = np.array_split(idx, 5)
pred = np.zeros_like(y).reshape(psnr_mat.shape)
for f in folds:
    tr = np.setdiff1d(idx, f)
    A = X.reshape(psnr_mat.shape+(6,))[tr].reshape(-1,6); b=y.reshape(psnr_mat.shape)[tr].ravel()
    w,*_ = np.linalg.lstsq(np.c_[A, np.ones(len(A))], b, rcond=None)
    Af = X.reshape(psnr_mat.shape+(6,))[f].reshape(-1,6)
    pred[f] = (np.c_[Af, np.ones(len(Af))]@w).reshape(len(f), -1)
r2 = 1 - ((pred-y.reshape(psnr_mat.shape))**2).sum()/((y-y.mean())**2).sum()
print('score R2 = %.3f' % r2)

rand=[]; top=[]; oracle=[]
for i in range(S.shape[0]):
    j=int(torch.randint(0,C.shape[0],(1,),generator=g)); rand.append(psnr_mat[i,j])
    top.append(psnr_mat[i,int(pred[i].argmax())])
    oracle.append(psnr_mat[i].max())
res={'mean_psnr':round(float(psnr_mat.mean()),2),'std':round(float(psnr_mat.std()),2),
     'random':round(float(np.mean(rand)),2),'score_top1':round(float(np.mean(top)),2),
     'oracle_top1':round(float(np.mean(oracle)),2),'r2':round(float(r2),3),'features':rows}
res['gain_vs_random']=round(res['score_top1']-res['random'],2)
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT,'carrier_study.json'),'w'), indent=2)
np.save(os.path.join(OUT,'psnr_mat.npy'), psnr_mat); np.save(os.path.join(OUT,'feat_mat.npy'), feat_mat)
print('DONE')