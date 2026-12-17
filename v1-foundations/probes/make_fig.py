import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
ab=json.load(open(os.path.join(OUT,'ab_compare.json')))
main=json.load(open(os.path.join(OUT,'probe_main.json')))

fig,ax=plt.subplots(1,3,figsize=(13,3.6))
for k,c,m in [('base','#c0392b','o'),('robust','#2471a3','s')]:
    xs=[r['d_stego'] for r in ab[k]['sweep']]; ys=[r['d_secret'] for r in ab[k]['sweep']]
    ax[0].plot(xs,ys,marker=m,color=c,label=k)
    for x,y,r in zip(xs,ys,ab[k]['sweep']):
        ax[0].annotate(f"{r['gain']}x",(x,y),textcoords='offset points',xytext=(4,-10),fontsize=7,color=c)
ax[0].set_xlabel('stego PSNR drop (dB)'); ax[0].set_ylabel('secret PSNR drop (dB)')
ax[0].set_title('(a) Sensitivity transfer'); ax[0].legend(); ax[0].grid(alpha=.3)

bands=main['band_sensitivity']
names=list(bands.keys()); vals=[bands[n]['d_secret'] for n in names]
ax[1].bar(names,vals,color='#7d3c98')
for i,v in enumerate(vals): ax[1].text(i,v+0.05,f'{v:.2f}',ha='center',fontsize=8)
ax[1].set_ylabel('secret PSNR drop (dB)'); ax[1].set_title('(b) Band sensitivity (equal-energy)')
ax[1].grid(axis='y',alpha=.3)

cases=['noise20','blur3','down2']; opsel={'noise20':'gauss3','blur3':'unsharp05','down2':'unsharp05'}
import numpy as np
w=0.35; x=np.arange(3)
b=[ab['base']['transfer'][c]['ops'][opsel[c]]['delta'] for c in cases]
r=[ab['robust']['transfer'][c]['ops'][opsel[c]]['delta'] for c in cases]
ax[2].bar(x-w/2,b,w,label='base',color='#c0392b'); ax[2].bar(x+w/2,r,w,label='robust',color='#2471a3')
ax[2].set_xticks(x); ax[2].set_xticklabels([f'{c}\n({opsel[c]})' for c in cases],fontsize=8)
ax[2].axhline(0,color='k',lw=.8); ax[2].set_ylabel('secret PSNR change (dB)')
ax[2].set_title('(c) Generic operator applied on stego'); ax[2].legend(); ax[2].grid(axis='y',alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT,'probe_fig.png'),dpi=150)
print('saved')