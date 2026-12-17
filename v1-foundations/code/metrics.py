import torch, torch.nn.functional as F

def psnr(a, b):
    mse = F.mse_loss(a.clamp(0,1), b.clamp(0,1)).item()
    return 99.0 if mse <= 1e-12 else 10*torch.log10(torch.tensor(1.0/mse)).item()

def _ssim_1ch(x, y, win=11, C1=0.01**2, C2=0.03**2):
    k = win
    ax = torch.arange(k, dtype=x.dtype, device=x.device) - k//2
    g = torch.exp(-(ax**2)/(2*(1.5**2))); g = g/g.sum()
    w = (g[:,None]*g[None,:])[None,None].expand(1,1,k,k)
    def filt(z): return F.conv2d(z, w, padding=k//2)
    mu_x, mu_y = filt(x), filt(y)
    sx = filt(x*x) - mu_x**2; sy = filt(y*y) - mu_y**2; sxy = filt(x*y) - mu_x*mu_y
    num = (2*mu_x*mu_y + C1)*(2*sxy + C2)
    den = (mu_x**2 + mu_y**2 + C1)*(sx + sy + C2)
    return (num/den).mean()

def ssim(a, b):
    if a.dim() == 3: a, b = a[None], b[None]
    n = a.shape[0]*a.shape[1]
    return sum(_ssim_1ch(a[i:i+1,c:c+1], b[i:i+1,c:c+1]) for i in range(a.shape[0]) for c in range(a.shape[1])).item()/n

def report(secret_hat, gt, stego, cover, stego_hat=None):
    out = {'secret_psnr': psnr(secret_hat, gt), 'secret_ssim': ssim(secret_hat, gt),
           'stego_psnr': psnr(stego, cover), 'stego_ssim': ssim(stego, cover)}
    if stego_hat is not None:
        out['stego_hat_psnr'] = psnr(stego_hat, cover); out['stego_hat_ssim'] = ssim(stego_hat, cover)
    return out

if __name__ == '__main__':
    import sys; sys.path.insert(0,'.'); 
    from data import load_rgb, degrade, list_div2k
    p = list_div2k('valid')[0]
    x = load_rgb(p, 256)
    for kind, lv in [('denoise',25),('deblur',15),('sr',4),('mixed',0)]:
        y = degrade(x, kind, lv)
        print(kind, 'psnr to clean %.2f' % psnr(y, x), 'ssim %.3f' % ssim(y, x))