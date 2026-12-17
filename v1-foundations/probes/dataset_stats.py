import os, glob, json, random
from PIL import Image
import numpy as np

def stats(d, n=150, seed=0):
    files = sorted(glob.glob(os.path.join(d,'*.png')) + glob.glob(os.path.join(d,'*.jpg')))
    random.Random(seed).shuffle(files)
    sizes, modes = [], {}
    for p in files[:n]:
        try:
            im = Image.open(p); sizes.append(im.size); modes[im.mode] = modes.get(im.mode,0)+1
        except Exception as e:
            print('ERR', p, e)
    ws = np.array([s[0] for s in sizes]); hs = np.array([s[1] for s in sizes])
    return {'n_total': len(files), 'n_sampled': len(sizes),
            'w_min': int(ws.min()), 'w_med': int(np.median(ws)), 'w_max': int(ws.max()),
            'h_min': int(hs.min()), 'h_med': int(np.median(hs)), 'h_max': int(hs.max()), 'modes': modes}

base = r'D:\research\CV\智库数据集'
out = {}
for name in ['DIV2K_train_HR','DIV2K_valid_HR','COCO_valid','ImageNet_train']:
    out[name] = stats(os.path.join(base,name))
    print(name, out[name])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'out','dataset_stats.json'),'w'), indent=2)