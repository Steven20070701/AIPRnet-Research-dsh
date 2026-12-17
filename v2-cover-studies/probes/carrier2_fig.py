import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'out')
a=json.load(open(os.path.join(OUT,'carrier2_analysis.json')))
s=json.load(open(os.path.join(OUT,'carrier2_supp.json')))
fig,ax=plt.subplots(1,3,figsize=(14,3.8))
st=a['strategies']; order=['min_std','min_midE','random','min_edge','min_HH','max_LLcorr','min_LLdist','global_best_LOO','oracle(any cover)']
vals=[st.get(k) for k in order[:-1]]+[a['oracle_top1']]
cols=['#c0392b' if (v is not None and v<st['random']) else '#2471a3' for v in vals]
ax[0].barh(order, vals, color=cols)
for i,v in enumerate(vals): ax[0].text(v+0.05,i,f'{v:.2f}',va='center',fontsize=8)
ax[0].axvline(st['random'],color='k',ls='--',lw=.8); ax[0].set_xlim(26,33)
ax[0].set_title('(a) Cover selection strategies'); ax[0].tick_params(labelsize=8)
tr=s['trial']; ax[1].plot([t['N'] for t in tr],[t['psnr'] for t in tr],'o-',label='trial-and-error (client)')
ax[1].axhline(a['oracle_top1'],color='r',ls=':',label='oracle (best cover)')
ax[1].axhline(st['random'],color='k',ls='--',lw=.8,label='random')
ax[1].set_xscale('log',base=2); ax[1].set_xlabel('number of tried covers'); ax[1].set_ylabel('secret PSNR (dB)')
ax[1].set_title('(b) Trial-based selection'); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
hb=s['hh_bins']; xs=[(b['lo']+b['hi'])/2 for b in hb]; ys=[b['psnr'] for b in hb]
ax[2].plot(xs,ys,'s-',color='#7d3c98'); ax[2].set_xlabel('cover HH energy'); ax[2].set_ylabel('secret PSNR (dB)')
ax[2].set_title('(c) Too smooth / too textured'); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT,'carrier2_fig.png'),dpi=150)
print('saved')