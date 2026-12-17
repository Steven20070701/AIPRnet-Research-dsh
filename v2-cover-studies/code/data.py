import os, glob, random
import numpy as np, torch
from PIL import Image
import torch.nn.functional as F

ROOT = r'D:\research\CV\智库数据集'

def list_div2k(split='train'):
    d = os.path.join(ROOT, 'DIV2K_train_HR' if split=='train' else 'DIV2K_valid_HR')
    return sorted(glob.glob(os.path.join(d,'*.png')))

def list_coco():
    return sorted(glob.glob(os.path.join(ROOT,'COCO_valid','*.jpg')))

def list_imagenet():
    return sorted(glob.glob(os.path.join(ROOT,'ImageNet_train','*.png')))

def load_rgb(path, size=None):
    im = Image.open(path).convert('RGB')
    if size: im = im.resize((size,size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).astype(np.float32)/255.).permute(2,0,1)

def random_crop(img, size, rng=random):
    _,h,w = img.shape
    if h < size or w < size:
        img = F.interpolate(img[None], size=(max(size,h),max(size,w)), mode='bicubic', align_corners=False)[0]
        _,h,w = img.shape
    y = rng.randint(0,h-size); x = rng.randint(0,w-size)
    return img[:, y:y+size, x:x+size]

def gblur(x, k=15, sigma=None):
    sq = x.dim() == 3
    if sq: x = x[None]
    sigma = sigma or 0.3*((k-1)*0.5-1)+0.8
    ax = torch.arange(k)-k//2
    g = torch.exp(-(ax**2)/(2*sigma**2)); g = g/g.sum()
    w = (g[:,None]*g[None,:])[None,None]
    w = w.expand(x.shape[1],1,k,k)
    out = F.conv2d(x, w, padding=k//2, groups=x.shape[1])
    return out[0] if sq else out

def degrade(x, kind='denoise', level=25, rng=None):
    if kind=='denoise':
        return (x + torch.randn_like(x)*level/255.).clamp(0,1)
    if kind=='deblur':
        return gblur(x, k=int(level)|1)
    if kind=='sr':
        s = int(level)
        lr = F.interpolate(x[None], scale_factor=1./s, mode='bicubic', align_corners=False, antialias=True)
        return F.interpolate(lr, size=x.shape[-2:], mode='bicubic', align_corners=False)[0].clamp(0,1)
    if kind=='mixed':
        return degrade(degrade(degrade(x,'denoise',10),'deblur',9),'sr',2)
    raise ValueError(kind)

if __name__ == '__main__':
    for name, fn in [('DIV2K',list_div2k),('COCO',list_coco),('ImageNet',list_imagenet)]:
        f = fn(); print(name, len(f), f[0] if f else '')