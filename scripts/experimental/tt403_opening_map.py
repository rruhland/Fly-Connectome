"""Plot the complete 32-opening physical cohort at the same receive depth."""
from matplotlib import pyplot as plt
from .tt4_transfer_trial import _read
from .tt403_direct_coverage import ROOT
from .tt403_direct_report import outcome


def plot():
    fig, axes=plt.subplots(1,2,figsize=(10,3.8),sharex=True,sharey=True,layout='constrained')
    types=[('legal','Legal return','o','#087e70'),('touched_fault','Contact, fault','^','#b66919'),
           ('untouched','Missed contact','x','#9c394c')]
    for ax,role,name in zip(axes,('raw','relative'),('Original direct controller','Paddle-relative correction'),strict=True):
        tape=_read(ROOT/f'{role}.json.gz')
        entries=[r['placements']['delivered'][0] for r in tape['rows']]
        if len(entries)!=32 or any(not o['receive_line'] or o['leg']!=0 for o in entries):
            raise ValueError('Every assigned opening needs an actual measured crossing')
        for state,label,marker,color in types:
            coords=[o['receive_line']['xyz'] for o in entries if outcome(o)==state]
            ax.scatter([p[0] for p in coords],[p[2] for p in coords],s=34,marker=marker,color=color,label=label)
        ax.set_title(f"{name}\n{sum(o['near_landed'] for o in entries)} of 32 openings returned",fontsize=12)
        ax.set_xlabel('Lateral ball position (m)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Ball height (m)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('The same incoming shots, measured 1.10 m from the net on the arm’s side',fontsize=14)
    fig.savefig(ROOT/'openings.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    plot()
