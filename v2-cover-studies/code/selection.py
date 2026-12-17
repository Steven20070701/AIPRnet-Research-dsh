"""客户端载体选择模块：恒等往返 / 复原代理 / 全局池 三种打分器。

用法（任意满足 hide/reveal 接口的隐藏器）：
    sel = CarrierSelector(hider, restorer=None, n_trials=16, n_z=2)
    best_cover, scores = sel.select(secret, candidate_covers)

接口约定：
    hider.hide(secret, cover) -> (stego, aux)
    hider.reveal(stego, z)    -> (secret_hat, cover_hat)
    restorer(stego)           -> stego'   # 可选，模拟云端复原
"""
import torch, torch.nn.functional as F

def psnr(a, b):
    mse = F.mse_loss(a.clamp(0,1), b.clamp(0,1)).item()
    return 99.0 if mse <= 1e-12 else 10*torch.log10(torch.tensor(1.0/mse)).item()

class CarrierSelector:
    def __init__(self, hider, restorer=None, n_z=2, device='cpu'):
        self.hider = hider.eval() if hasattr(hider,'eval') else hider
        self.restorer = restorer.eval() if (restorer is not None and hasattr(restorer,'eval')) else restorer
        self.n_z = n_z
        self.device = device

    @torch.no_grad()
    def score(self, secret, covers):
        """secret: (1,3,H,W) 或 (3,H,W)；covers: (K,3,H,W)。返回 (K,) PSNR，越高越好。"""
        if secret.dim() == 3: secret = secret[None]
        if covers.dim() == 3: covers = covers[None]
        K = covers.shape[0]
        s = secret.expand(K, -1, -1, -1)
        st, _ = self.hider.hide(s, covers)
        if self.restorer is not None:
            st = self.restorer(st)
        vals = torch.zeros(K)
        for _ in range(self.n_z):
            z = torch.randn_like(s)
            rec, _ = self.hider.reveal(st, z)
            for k in range(K):
                vals[k] += psnr(rec[k], secret[0])
        return vals / self.n_z

    @torch.no_grad()
    def select(self, secret, covers):
        sc = self.score(secret, covers)
        j = int(sc.argmax())
        return covers[j:j+1], sc

    @torch.no_grad()
    def rank_pool(self, secrets, covers):
        """离线池打分：对每张候选载体，算它在 secret 集上的平均分。返回 (K,) 均值与 (S,K) 矩阵。"""
        M = []
        for i in range(secrets.shape[0]):
            M.append(self.score(secrets[i:i+1], covers).numpy())
        import numpy as np
        M = np.stack(M)
        return M.mean(0), M

if __name__ == '__main__':
    import sys, os, glob, random
    _HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'probes')); sys.path.insert(0, _HERE)
    from mininn import HideNet
    from PIL import Image
    import numpy as np
    torch.set_num_threads(8)
    OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'probes','out')
    ck = torch.load(os.path.join(OUT,'ckpt_div2k.pt'))
    inn = HideNet(10,40); inn.load_state_dict(ck['net']); inn.eval()
    def crop(p, size=128, seed=0):
        im = Image.open(p).convert('RGB'); w,h = im.size
        r = random.Random(seed); x = r.randint(0,max(0,w-size)); y = r.randint(0,max(0,h-size))
        return torch.from_numpy(np.asarray(im.crop((x,y,x+size,y+size))).astype(np.float32)/255.).permute(2,0,1)
    pdir = r'D:\research\CV\智库数据集\DIV2K_train_HR'
    files = sorted(glob.glob(os.path.join(pdir,'*.png')))[:10]
    covers = torch.stack([crop(p, seed=i) for i,p in enumerate(files)])
    secret = crop(r'D:\research\CV\智库数据集\DIV2K_valid_HR\0801.png', seed=3)
    sel = CarrierSelector(inn, restorer=None, n_z=2)
    best, sc = sel.select(secret, covers)
    print('scores', [round(float(x),2) for x in sc])
    print('best idx', int(sc.argmax()), 'best psnr', round(float(sc.max()),2))
    mean, M = sel.rank_pool(torch.stack([secret, secret.flip(-1)]), covers)
    print('pool mean top1', round(float(mean.max()),2))