import sys, os, json, itertools, random
import numpy as np
from scipy.stats import spearmanr, kendalltau
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
d=np.load(os.path.join(OUT,'carrier2.npz'), allow_pickle=True)
P=d['P']; F=d['F']; pool=d['pool']; names=[str(x) for x in d['names']]
NS, NC = P.shape
print('P', P.shape, 'mean %.2f std %.2f' % (P.mean(), P.std()))
mu = P.mean()
ss_tot = ((P-mu)**2).sum()
ss_sec = NC*((P.mean(1)-mu)**2).sum()
ss_cov = NS*((P.mean(0)-mu)**2).sum()
ss_res = ss_tot - ss_sec - ss_cov
decomp = {'secret': round(float(ss_sec/ss_tot),3), 'cover': round(float(ss_cov/ss_tot),3), 'interaction': round(float(ss_res/ss_tot),3)}
print('variance decomposition', decomp)
cors=[]
for k,nm in enumerate(names):
    rho,_ = spearmanr(F[:,:,k].ravel(), P.ravel())
    taus=[kendalltau(F[i,:,k], P[i,:])[0] for i in range(NS)]
    cors.append({'feat':nm,'spearman':round(float(rho),3),'kendall':round(float(np.nanmean(taus)),3)})
cors=sorted(cors, key=lambda r:-abs(r['kendall']))
print(json.dumps(cors))
idx = {nm:k for k,nm in enumerate(names)}
strategies={}
strategies['random'] = round(float(mu),2)
for feat, sign, label in [('HH_energy',-1,'min_HH'),('edge',-1,'min_edge'),('mid_energy',-1,'min_midE'),
    ('mid_energy',1,'max_midE'),('LL_dist',-1,'min_LLdist'),('LL_corr',1,'max_LLcorr'),
    ('std',1,'max_std'),('std',-1,'min_std'),('color_dist',-1,'min_color'),('hf_ratio',-1,'min_hfratio')]:
    j = F[:,:,idx[feat]].argmax(1) if sign>0 else F[:,:,idx[feat]].argmin(1)
    strategies[label] = round(float(np.mean([P[i,j[i]] for i in range(NS)])),2)
glob=[]
for i in range(NS):
    m = np.delete(P, i, 0).mean(0)
    glob.append(P[i, m.argmax()])
strategies['global_best_LOO'] = round(float(np.mean(glob)),2)
curve=[]
for k in [1,2,4,8,16,32]:
    hh=[]; orc=[]
    for i in range(NS):
        m = np.delete(P, i, 0).mean(0)
        cand = m.argsort()[::-1][:k]
        hh.append(P[i, cand[F[i,cand,idx['HH_energy']].argmin()]])
        orc.append(P[i, cand].max())
    curve.append({'k':k,'pool+HH':round(float(np.mean(hh)),2),'pool_oracle':round(float(np.mean(orc)),2)})
print(json.dumps(curve))
rng=np.random.RandomState(0)
rand_curve=[]
for k in [1,2,4,8,16,32]:
    vals=[]
    for _ in range(30):
        for i in range(NS):
            js=rng.choice(NC,k,replace=False)
            vals.append(P[i,js].max())
    rand_curve.append({'k':k,'best_of_k_random':round(float(np.mean(vals)),2)})
taus=[kendalltau(P[i],P[j])[0] for i,j in itertools.combinations(range(NS),2)]
stability=float(np.nanmean(taus))
X=F.reshape(-1,len(names)); y=P.reshape(-1)
X=(X-X.mean(0))/(X.std(0)+1e-8)
X=X.reshape(NS,NC,len(names))
idx_s=np.arange(NS); rng.shuffle(idx_s); folds=np.array_split(idx_s,5)
pred=np.zeros_like(P)
for f in folds:
    tr=np.setdiff1d(idx_s,f)
    A=X[tr].reshape(-1,len(names)); b=P[tr].ravel()
    w,*_=np.linalg.lstsq(np.c_[A,np.ones(len(A))], b, rcond=None)
    Af=X[f].reshape(-1,len(names))
    pred[f]=(np.c_[Af,np.ones(len(Af))]@w).reshape(len(f),-1)
r2=1-((pred-P)**2).sum()/((P-mu)**2).sum()
lin_gain=float(np.mean([P[i,pred[i].argmax()] for i in range(NS)]))
import torch, torch.nn as nn
torch.set_num_threads(4)
torch.manual_seed(0)
net=nn.Sequential(nn.Linear(len(names),64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,1))
opt=torch.optim.Adam(net.parameters(),1e-3)
Xt=torch.tensor(X.reshape(-1,len(names)),dtype=torch.float32); yt=torch.tensor(P.ravel(),dtype=torch.float32)
for ep in range(80):
    perm=torch.randperm(len(Xt))
    for s in range(0,len(Xt),512):
        b=perm[s:s+512]
        loss=((net(Xt[b]).squeeze()-yt[b])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    predm=net(Xt).squeeze().numpy().reshape(NS,NC)
r2m=1-((predm-P)**2).sum()/((P-mu)**2).sum()
mlp_gain=float(np.mean([P[i,predm[i].argmax()] for i in range(NS)]))
res={'n_secret':int(NS),'n_cover':int(NC),'mean':round(float(mu),2),'std':round(float(P.std()),2),
     'decomposition':decomp,'correlations':cors,'strategies':strategies,'pool_curve':curve,
     'random_curve':rand_curve,'kendall_between_secrets':round(stability,3),
     'linear_r2':round(float(r2),3),'linear_top1':round(lin_gain,2),
     'mlp_r2':round(float(r2m),3),'mlp_top1':round(mlp_gain,2),
     'oracle_top1':round(float(P.max(1).mean()),2)}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT,'carrier2_analysis.json'),'w'), indent=2)
print('DONE')