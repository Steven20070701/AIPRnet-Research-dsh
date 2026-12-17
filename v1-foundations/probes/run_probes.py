import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from mininn import *

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE,'out')
def log(*a): print(*a, flush=True)

ck = torch.load(os.path.join(OUT,'ckpt.pt'))
net = HideNet(8, 32); net.load_state_dict(ck['net']); net.eval()
test, cover, stego = ck['secret'], ck['cover'], ck['stego']
with torch.no_grad():
    s_rec, _ = net.reveal(stego, torch.randn_like(test))
base_st = psnr(stego, cover); base_se = psnr(s_rec, test)
res = {'baseline': {'psnr_stego_cover': round(base_st,2), 'psnr_secret': round(base_se,2)}}
log(res['baseline'])

# probe 1: perturbation -> secret 误差传导
sweep = []
for sig in [0.5, 1, 2, 4, 8, 16]:
    g = torch.Generator().manual_seed(100+int(sig*10))
    with torch.no_grad():
        st_p = stego + torch.randn(stego.shape, generator=g)*sig/255.
        s_p, _ = net.reveal(st_p, torch.randn(test.shape, generator=g))
    ps = psnr(st_p, cover); psec = psnr(s_p, test)
    sweep.append({'sigma_255': sig, 'stego_psnr': round(ps,2), 'secret_psnr': round(psec,2),
                  'd_stego': round(base_st-ps,2), 'd_secret': round(base_se-psec,2),
                  'gain': round((base_se-psec)/(base_st-ps),2) if abs(base_st-ps)>1e-3 else None})
res['perturbation_sweep'] = sweep; log('sweep', sweep[-3:])

# probe 2: 频带敏感性
def band_perturb(img, band, sig, gen):
    coef = dwt(img).clone()
    for c in range(3):
        coef[:, 4*c+band] += torch.randn(coef[:,4*c+band].shape, generator=gen)*sig/255.
    return iwt(coef)
band_res = {}
for name, b in {'LL':0,'LH':1,'HL':2,'HH':3}.items():
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        st_b = band_perturb(stego, b, 8, g)
        s_b, _ = net.reveal(st_b, torch.randn(test.shape, generator=g))
    band_res[name] = {'stego_psnr': round(psnr(st_b,cover),2), 'secret_psnr': round(psnr(s_b,test),2),
                      'd_secret': round(base_se-psnr(s_b,test),2)}
res['band_sensitivity'] = band_res; log('bands', band_res)

# probe 3: 复原算子转移
def gblur(x,k):
    w = torch.tensor([[1.,2.,1.]]); w=(w.T@w); w=w/w.sum()
    if k==5:
        w1=torch.tensor([[1.,4.,6.,4.,1.]]); w=(w1.T@w1); w=w/w.sum()
    w = w.expand(x.shape[1],1,-1,-1)
    return F.conv2d(x,w,padding=k//2,groups=x.shape[1])
def sharpen(x):
    w = torch.tensor([[0.,-1.,0.],[-1.,5.,-1.],[0.,-1.,0.]]).expand(x.shape[1],1,3,3)
    return F.conv2d(x,w,padding=1,groups=x.shape[1]).clamp(0,1)
def downup(x,f):
    return F.interpolate(F.avg_pool2d(x,f), size=x.shape[-2:], mode='bicubic', align_corners=False).clamp(0,1)
ops = {'gauss3': lambda x: gblur(x,3), 'gauss5': lambda x: gblur(x,5), 'sharpen': sharpen,
       'downup2': lambda x: downup(x,2), 'downup4': lambda x: downup(x,4),
       'quant32': lambda x: (x*31).round()/31.}
op_res = {}
for name, fn in ops.items():
    with torch.no_grad():
        st_o = fn(stego)
        s_o, _ = net.reveal(st_o, torch.randn(test.shape, generator=torch.Generator().manual_seed(3)))
    op_res[name] = {'stego_psnr': round(psnr(st_o,cover),2), 'secret_psnr': round(psnr(s_o,test),2),
                    'd_stego': round(psnr(st_o,cover)-base_st,2), 'd_secret': round(psnr(s_o,test)-base_se,2)}
res['operator_transfer'] = op_res; log('ops', op_res)

# probe 4: 载体条件
imgs = torch.stack([test[i] for i in range(4)])
allc = torch.cat([ck['secret'], ck['cover'], imgs], 0)
def ll(c): return dwt(c)[:,0:3]
def hf(c):
    d = dwt(c); return (d[:,3:6]**2 + d[:,6:9]**2 + d[:,9:12]**2).mean(dim=(1,2,3))
cov_res = {}
for name in ['random','struct','high_hf','low_hf']:
    idxs=[]
    for i in range(4):
        if name=='random':
            idxs.append(int(torch.randint(0, allc.shape[0], (1,), generator=torch.Generator().manual_seed(50+i))))
        elif name=='struct':
            d = (ll(allc)-ll(allc[i:i+1])).pow(2).mean(dim=(1,2,3)); idxs.append(int(d.argmin()))
        elif name=='high_hf': idxs.append(int(hf(allc).argmax()))
        else: idxs.append(int(hf(allc).argmin()))
    cov = allc[torch.tensor(idxs)]
    with torch.no_grad():
        st_c, _ = net.hide(imgs, cov)
        s_c, _ = net.reveal(st_c, torch.randn(imgs.shape, generator=torch.Generator().manual_seed(11)))
    cov_res[name] = {'idx': idxs, 'psnr_stego_cover': round(psnr(st_c,cov),2),
                     'psnr_secret': round(psnr(s_c,imgs),2)}
res['cover_conditioning'] = cov_res; log('cover', cov_res)

json.dump(res, open(os.path.join(OUT,'probe_main.json'),'w'), indent=2, ensure_ascii=False)
log('DONE')