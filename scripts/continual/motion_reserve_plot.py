"""CL1817. Descriptive ranges on common recorded commands."""
import gzip
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .motion_reserve import ROOT


def draw(d):
    real = np.array(d['encoder'])
    sim = np.stack([r['rest'] for k,v in d['replay'].items() for r in v]).reshape(-1,7,3)
    blue,red,ink = '#176389','#aa401b','#182c39'
    mpl.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                         'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.95))
    fig.subplots_adjust(left=.08,bottom=.24,right=.97,wspace=.27,top=.76)
    fig.text(.08,.91,'Same commands, different early shoulder motion',size=17,weight='bold')
    fig.text(.08,.846,'Eight recorded Desk 65 activations replayed from rest across 68 simulated offers.')
    t = np.arange(7)*1000./30.
    for j,ax in enumerate(axes):
        for z,c,name in ((sim,blue,'Simulation'),(real,red,'Physical arm')):
            a = z[:,:,j]
            x = t if c==blue else np.median(d['ms'],0)
            ax.fill_between(x,a.min(0),a.max(0),color=c,alpha=.17,linewidth=0)
            ax.plot(x,np.median(a,0),'-o',lw=2.1,ms=4,color=c,label=name)
        ax.spines[['bottom','left']].set_color('#aab8c0')
        ax.set_ylabel(['Shoulder','Elbow'][j]+' change (degrees)')
        ax.axhline(0,ls='--',color='#56707c',lw=.7,zorder=-1)
        ax.set_xticks(np.round(t))
        ax.set_xlabel('Time since first command (ms)')
        ax.axvline(t[4],ls=':',color=ink,lw=1,zorder=-1)
        ax.set_xlim(-5,205)
        ax.grid(axis='y',lw=.35,color='#c8d3da')
    axes[0].set_ylim(-2.65,.5)
    axes[0].legend(frameon=False,loc='lower left')
    fig.text(.08,.091,'Lines show medians. Bands span all readings. The dotted line marks read four at about 133 ms.',size=10)
    fig.text(.08,.045,'Offsets use each first reading. Simulated offers include repeated settings. No real contact labels are assumed.',
             color='#435b69',size=9)
    fig.savefig(ROOT/'direction.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw(json.loads(gzip.decompress((ROOT/'matched.json.gz').read_bytes())))
