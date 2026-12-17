import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from mininn import *

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE,'out'); os.makedirs(OUT, exist_ok=True)
def log(*a):
    print(*a, flush=True)

WALL = r'C:\Windows\Web\Wallpaper'
paths = []
for root, dirs, files in os.walk(WALL):
    for f in sorted(files):
        p = os.path.join(root,f)
        if f.lower().endswith(('.jpg','.png')) and os.path.getsize(p) > 200*1024:
            paths.append(p)
paths = paths[:20]
log('images', len(paths))
imgs = load_images(paths, size=112)
torch.manual_seed(1)
perm = torch.randperm(len(imgs))
pool, test = imgs[perm[:16]], imgs[perm[16:20]]
secret_tr, cover_tr = pool[:8], pool[8:16]

t0=time.time()
net = train_hidenet(secret_tr, cover_tr, n_blocks=8, width=32, iters=900, bs=4, lr=1.5e-3, seed=0, log=log)
log('train %.1fs' % (time.time()-t0))

with torch.no_grad():
    st, r = net.hide(test, cover_tr[:4])
    s_rec, _ = net.reveal(st, torch.randn_like(test))
    s_rev, _ = net.reveal(st, r)
base = {'psnr_stego_cover': round(psnr(st, cover_tr[:4]),2),
        'psnr_secret_rec': round(psnr(s_rec, test),2),
        'reversibility_psnr': round(psnr(s_rev, test),2)}
log('baseline', base)
torch.save({'net': net.state_dict(), 'secret': test, 'cover': cover_tr[:4], 'stego': st}, os.path.join(OUT,'ckpt.pt'))
json.dump(base, open(os.path.join(OUT,'baseline.json'),'w'))
log('DONE')