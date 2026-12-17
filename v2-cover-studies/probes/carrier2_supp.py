import os, json
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
d=np.load(os.path.join(OUT,'carrier2.npz'), allow_pickle=True)
P=d['P']; F=d['F']; pool=d['pool']; names=[str(x) for x in d['names']]
idx={n:i for i,n in enumerate(names)}
NS,NC=P.shape

# 1) 平滑度 vs 复原质量：分箱看是否非单调
def bin_curve(feat, q=10):
    x=F[:,:,idx[feat]].ravel(); y=P.ravel()
    qs=np.quantile(x, np.linspace(0,1,q+1))
    out=[]
    for i in range(q):
        m=(x>=qs[i])&(x<=qs[i+1])
        out.append({'lo':round(float(qs[i]),5),'hi':round(float(qs[i+1]),5),'psnr':round(float(y[m].mean()),2),'n':int(m.sum())})
    return out
b_hh=bin_curve('HH_energy'); b_edge=bin_curve('edge')
print('HH bins', json.dumps(b_hh))
print('edge bins', json.dumps(b_edge))

# 2) 两个载体池对比
pool_res={}
for p,nm in [(0,'DIV2K'),(1,'ImageNet')]:
    m=pool==p
    pool_res[nm]={'mean_psnr':round(float(P[:,m].mean()),2),'std':round(float(P[:,m].std()),2)}
print('pool', pool_res)

# 3) 两段式：全局 top-k 池 + 结构相似（LL_dist）
two=[]
for k in [1,2,4,8,16]:
    vals=[]
    for i in range(NS):
        m=np.delete(P,i,0).mean(0); cand=m.argsort()[::-1][:k]
        vals.append(P[i, cand[F[i,cand,idx['LL_dist']].argmin()]])
    two.append({'k':k,'pool+LLdist':round(float(np.mean(vals)),2)})
print('two-stage', json.dumps(two))

# 4) 试藏 N 次（按真实往返质量挑）的增益（这是可实现的：客户端自测）
rng=np.random.RandomState(1); trial=[]
for k in [1,2,4,8,16,32,64]:
    vals=[]
    for _ in range(20):
        for i in range(NS):
            js=rng.choice(NC,k,replace=False); vals.append(P[i,js].max())
    trial.append({'N':k,'psnr':round(float(np.mean(vals)),2)})
print('trial', json.dumps(trial))

# 5) 全局好载体的稳定性：top-20 覆盖在不同 secret 子集上是否一致
sub=[np.random.RandomState(s).choice(NS,20,replace=False) for s in range(5)]
tops=[set(np.argsort(-P[s].mean(0))[:20].tolist()) for s in sub]
jac=[]
for a,b in zip(tops[:-1],tops[1:]):
    jac.append(len(a&b)/len(a|b))
print('top20 Jaccard across secret subsets %.3f' % float(np.mean(jac)))

json.dump({'hh_bins':b_hh,'edge_bins':b_edge,'pool':pool_res,'two_stage':two,'trial':trial,'top20_jaccard':round(float(np.mean(jac)),3)},
          open(os.path.join(OUT,'carrier2_supp.json'),'w'), indent=2)
print('DONE')