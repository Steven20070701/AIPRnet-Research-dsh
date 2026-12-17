import sys, os, json, glob, random
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, '..', 'code'))
import numpy as np, torch
from mininn import dwt
from data import load_rgb

def band_stats(files, n=200, size=256, seed=0):
    random.Random(seed).shuffle(files)
    rows=[]
    for p in files[:n]:
        x = load_rgb(p, size)[None]
        d = dwt(x)
        LL = d[:,0:3].pow(2).mean().item(); LH = d[:,3:6].pow(2).mean().item()
        HL = d[:,6:9].pow(2).mean().item(); HH = d[:,9:12].pow(2).mean().item()
        g = (x[...,:,1:]-x[...,:,:-1]).abs().mean().item() + (x[...,1:,:]-x[...,:-1,:]).abs().mean().item()
        rows.append([LL, LH, HL, HH, g])
    a = np.array(rows)
    return {'n': len(rows), 'LL': a[:,0].mean(), 'LH': a[:,1].mean(), 'HL': a[:,2].mean(), 'HH': a[:,3].mean(), 'edge': a[:,4].mean()}

sets = {
 'DIV2K_train': sorted(glob.glob(r'D:\research\CV\智库数据集\DIV2K_train_HR\*.png')),
 'DIV2K_valid': sorted(glob.glob(r'D:\research\CV\智库数据集\DIV2K_valid_HR\*.png')),
 'COCO_valid': sorted(glob.glob(r'D:\research\CV\智库数据集\COCO_valid\*.jpg')),
 'ImageNet_train': sorted(glob.glob(r'D:\research\CV\智库数据集\ImageNet_train\*.png')),
}

out={}
for k,v in sets.items():
    s = band_stats(v, n=150)
    ratio_mid = (s['LH']+s['HL'])/(s['LL']+1e-9)
    s['mid_over_LL'] = ratio_mid
    out[k]=s
    print(k, {kk: round(vv,5) if isinstance(vv,float) else vv for kk,vv in s.items()})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'out','band_stats.json'),'w'), indent=2)