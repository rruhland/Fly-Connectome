"""Show measured contact position and time by outcome for the mixed partner."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .tt4_transfer_trial import _read,_hash

ROOT = Path('artifacts/tt1252_pressure_audit')


def run():
    f = ROOT/'replies.json.gz'
    assert _hash(f)==_read(ROOT/'summary.json')['receipts']
    rows = _read(f)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#152d3f',
                         'axes.labelcolor':'#425f71','axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#a4bbc5','xtick.color':'#425f71','ytick.color':'#425f71'})
    fig,(a,b) = plt.subplots(1,2,figsize=(11.2,5.25))
    fig.subplots_adjust(left=.082,right=.974,bottom=.235,top=.732,wspace=.255)
    fig.text(.035,.889,'How the arm handled 36 changing shots',fontsize=20,weight='bold')
    fig.text(.035,.82,'12 practice streaks    /    All 36 replies reached the paddle    /    Openings excluded',color='#425f71',fontsize=11)
    a.set(xlim=(-50,50),ylim=(.9,1.36),xticks=[-40,-20,0,20,40],
          xlabel='Lateral position at contact (cm)',ylabel='Contact height (m)')
    b.set(xlim=(75,450),ylim=(1.9,5.25),xticks=[100,150,200,250,300,350,400],
          xlabel='Time from bounce to contact (ms)',ylabel='Incoming speed along table (m/s)')
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(color='#e3ebef',lw=.7)
    for lo,hi in [(-50,-40),(40,50)]:
        a.axvspan(lo,hi,color='#e9f3f4',zorder=-2)
    a.axhspan(1.25,1.36,color='#e9f3f4',zorder=-2)
    a.axhline(1.25,color='#69959d',lw=1,ls=':')
    b.axvspan(75,150,color='#fcebe6',zorder=-2)
    b.text(112,2.2,'0 of 4',color='#a93419',weight='bold',ha='center')
    for ok,marker,color,label in [(True,'o','#007a78','24 legal returns'),(False,'X','#c64a27','12 arm faults')]:
        group = [r for r in rows if r['paid']==ok]
        pose = np.array([r['touch'] for r in group])
        opts = dict(color=color,marker=marker,s=76,edgecolors='white',lw=.8,alpha=.86)
        a.scatter(100*pose[:,0],pose[:,2],label=label,**opts)
        b.scatter([1000*r['timing']['near_pickup'] for r in group],
                  [r['v']['pace'] for r in group],**opts)
    a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.14,-.45),frameon=False,handletextpad=.3)
    fig.text(.53,.055,'TT1251   •   SO-101 simulation   •   Speed measured at y = −1.10 m',
             color='#425f71',fontsize=9)
    fig.savefig(ROOT/'shots.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    run()
