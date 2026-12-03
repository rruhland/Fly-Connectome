"""Plot the empirical fraction of complete games attaining each rally length."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import tt425_carried_history as course
from .tt4_transfer_trial import _read


def draw():
    initial=_read(course.ROOT/'results.json')['roles']
    repeat=_read(course.ROOT/'confirmation/results.json')['roles']
    mixed=_read(course.ROOT/'confirmation/mixed/results.json')
    panels=[('Initial wider test · 24 games',{k:np.array(v['score'])[:,0] for k,v in initial.items()}),
            ('Fresh wider test · 40 games',{k:np.array(v['score'])[:,0] for k,v in repeat.items()}),
            ('Mixed shots · 24 games',{k:np.array(v['own']) for k,v in mixed.items()})]
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.8),sharey=True)
    high=max(8,max(int(max(a)) for _,d in panels for a in d.values()))
    xs=np.arange(0,high+2)
    for ax,(title,data) in zip(axes,panels,strict=True):
        for role,label,color,marker in [('entry','Before practice','#777777','o'),('trained','After practice','#007a71','s')]:
            ys=[100*np.mean(data[role]>=k) for k in xs]
            ax.step(xs,ys,where='post',label=label,color=color,linewidth=2)
            ax.plot(xs,ys,marker=marker,color=color,linestyle='none',markersize=3)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Legal arm returns in a point')
        ax.grid(axis='y',alpha=.26)
        ax.set_xlim(0,high+1)
        ax.set_xticks(np.arange(0,high+2,2))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Games reaching that length (%)')
    axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle('Rally length before and after 24 assisted practice games',fontsize=14)
    fig.tight_layout()
    fig.savefig(course.ROOT/'rally-length.png',dpi=170,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw()
