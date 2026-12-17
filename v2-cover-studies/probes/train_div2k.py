import sys, os, glob, time, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from mininn import *
torch.set_num_threads(8)
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
def log(*a): print(*a, flush=True)

DIV = r'D:\research\CV\智库数据集\DIV2K_train_HR'
VAL = r'D:\research\CV\智库数据集\DIV2K_valid_HR'

def load_crops(dirpath, n, size=128, seed=0):
    files = sorted(glob.glob(os.path.join(dirpath,'*.png')))
    rng = random.Random(seed); rng.shuffle(files)
    out=[]
    for p in files[:n]:
        im = Image.open(p).convert('RGB')
        w,h = im.size
        cw = rng.randint(0, max(0,w-size)); ch = rng.randint(0, max(0,h-size))
        im = im.crop((cw,ch,cw+size,ch+size))
        out.append(torch.from_numpy(np.asarray(im).astype(np.float32)/255.).permute(2,0,1))
    return torch.stack(out)

t0=time.time()
tr = load_crops(DIV, 160, 128, seed=0)
va = load_crops(VAL, 20, 128, seed=1)
log('loaded', tr.shape, va.shape, '%.1fs'%(time.time()-t0))
torch.save({'train':tr,'val':va}, os.path.join(OUT,'div2k_crops.pt'))

set_seed(0)
g = torch.Generator().manual_seed(0)
net = HideNet(10, 40)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
t0=time.time()
N=160
for it in range(1200):
    idx = torch.randint(0, N, (4,), generator=g)
    sidx = idx
    cidx = (idx + 53) % N
    s, c = tr[sidx], tr[cidx]
    stego, r = net.hide(s, c)
    z = torch.randn(s.shape, generator=g)
    s_rec, c_rec = net.reveal(stego, z)
    l_vis = F.mse_loss(stego, c)
    l_inv = F.mse_loss(s_rec, s) + 0.3*F.mse_loss(c_rec, c)
    l_lat = r.mean().pow(2) + (r.std()-1).pow(2)
    loss = 6.0*l_vis + 8.0*l_inv + 0.5*l_lat
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    if it % 200 == 0: log('iter', it, 'loss %.4f vis %.4f inv %.4f' % (loss.item(), l_vis.item(), l_inv.item()))
log('train %.1fs' % (time.time()-t0))
net.eval()
with torch.no_grad():
    st,_ = net.hide(va, tr[:20])
    s0,_ = net.reveal(st, torch.randn(va.shape, generator=g))
    log('val stego/cover %.2f  secret %.2f' % (psnr(st,tr[:20]), psnr(s0,va)))
torch.save({'net':net.state_dict()}, os.path.join(OUT,'ckpt_div2k.pt'))
log('DONE')