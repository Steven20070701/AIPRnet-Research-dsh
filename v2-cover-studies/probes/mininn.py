import math, os, json, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

def set_seed(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def psnr(a, b):
    mse = F.mse_loss(a.clamp(0,1), b.clamp(0,1)).item()
    return 99.0 if mse <= 1e-12 else 10*math.log10(1.0/mse)

memse = lambda a, b: F.mse_loss(a, b).item()

def _haar_kernels():
    k = torch.zeros(4,1,2,2)
    k[0,0] = torch.tensor([[1.,1.],[1.,1.]])/2
    k[1,0] = torch.tensor([[1.,1.],[-1.,-1.]])/2
    k[2,0] = torch.tensor([[1.,-1.],[1.,-1.]])/2
    k[3,0] = torch.tensor([[1.,-1.],[-1.,1.]])/2
    return k

HAAR = _haar_kernels()

def dwt(x):
    B,C,H,W = x.shape
    y = F.conv2d(x.reshape(B*C,1,H,W), HAAR.to(x.dtype), stride=2)
    return y.reshape(B, C*4, H//2, W//2)

def iwt(x):
    B,C4,H,W = x.shape
    C = C4//4
    y = F.conv_transpose2d(x.reshape(B*C,4,H,W), HAAR.to(x.dtype), stride=2)
    return y.reshape(B, C, H*2, W*2)

class ConvNet(nn.Module):
    def __init__(self, cin, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, width, 3, 1, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(width, width, 3, 1, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(width, 2*cin, 3, 1, 1))
    def forward(self, x):
        return self.net(x)

class Coupling(nn.Module):
    def __init__(self, cin, width=32):
        super().__init__()
        self.cin, self.f = cin, ConvNet(cin, width)
    def forward(self, x):
        x1, x2 = x.chunk(2, 1)
        s1, t1 = self.f(x2).chunk(2, 1)
        y1 = x1*torch.exp(1.5*torch.tanh(s1)) + t1
        s2, t2 = self.f(y1).chunk(2, 1)
        y2 = x2*torch.exp(1.5*torch.tanh(s2)) + t2
        return torch.cat([y1, y2], 1)
    def inverse(self, y):
        y1, y2 = y.chunk(2, 1)
        s2, t2 = self.f(y1).chunk(2, 1)
        x2 = (y2 - t2)*torch.exp(-1.5*torch.tanh(s2))
        s1, t1 = self.f(x2).chunk(2, 1)
        x1 = (y1 - t1)*torch.exp(-1.5*torch.tanh(s1))
        return torch.cat([x1, x2], 1)

class HideNet(nn.Module):
    def __init__(self, n_blocks=8, width=32, cimg=3):
        super().__init__()
        c_half = 4*cimg
        self.blocks = nn.ModuleList([Coupling(c_half, width) for _ in range(n_blocks)])
    def hide(self, secret, cover):
        x = torch.cat([dwt(secret), dwt(cover)], 1)
        for b in self.blocks:
            x = b(x)
        stego_s, r_s = x.chunk(2, 1)
        return iwt(stego_s), iwt(r_s)
    def reveal(self, stego, z):
        x = torch.cat([dwt(stego), dwt(z)], 1)
        for b in reversed(self.blocks):
            x = b.inverse(x)
        s, c = x.chunk(2, 1)
        return iwt(s), iwt(c)

def load_images(paths, size=128):
    from PIL import Image
    out = []
    for p in paths:
        im = Image.open(p).convert('RGB')
        w, h = im.size; s = min(w, h)
        im = im.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s)).resize((size, size), Image.BICUBIC)
        out.append(torch.from_numpy(np.asarray(im).astype(np.float32)/255.).permute(2,0,1))
    return torch.stack(out)

def train_hidenet(secret, cover, n_blocks=8, width=32, iters=300, bs=4, lr=1e-3, seed=0, log=None):
    set_seed(seed)
    net = HideNet(n_blocks, width)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = secret.shape[0]
    for it in range(iters):
        idx = torch.randint(0, n, (bs,))
        s, c = secret[idx], cover[idx]
        stego, r = net.hide(s, c)
        z = torch.randn_like(s)
        s_rec, c_rec = net.reveal(stego, z)
        l_inv = F.mse_loss(s_rec, s) + 0.3*F.mse_loss(c_rec, c)
        l_vis = F.mse_loss(stego, c)
        l_lat = r.mean().pow(2) + (r.std()-1).pow(2)
        loss = 6.0*l_vis + 8.0*l_inv + 0.5*l_lat
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if log and it % 100 == 0:
            log(f'    iter {it:4d} loss {loss.item():.3f} vis {l_vis.item():.4f} inv {l_inv.item():.4f}')
    net.eval()
    return net