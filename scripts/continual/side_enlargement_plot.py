"""CL1809. Plot only the identically timed side-camera sizes."""
import gzip
import json

import numpy as np

from .side_enlargement import ROOT


def main():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    d = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    obs = d['observations']['fast']
    fig,axes = plt.subplots(2,4,figsize=(13.3,6.2),sharey=True,sharex=True)
    fig.subplots_adjust(left=.083,right=.983,bottom=.179,top=.776,hspace=.40,wspace=.085)
    fg = '#142f45'
    palette = ['#142f45','#9babc2','#0d837a','#c97817']
    for i,(ax,group) in enumerate(zip(axes.ravel(),obs,strict=True)):
        for k,c in enumerate(['real','original','color','color-grip']):
            p = 'original' if k==0 else c
            samples = group[p][5:]
            held = d['stats']['fast'][p]['by_id'][i]['reference']
            t = np.array([x['stamp']*1000 for x in samples])
            y = [x['ratio'] if k==0 else x['ball'][2]/held for x in samples]
            ax.plot(t,y,'o-',lw=2 if k==0 else 1.6,markersize=4 if k==0 else 2.8,
                    color=palette[k],zorder=6-k)
        ax.axhspan(1.45,1.70,color='#f9e4e1',zorder=-1)
        ax.axhline(1.45,color='#cc6255',lw=.9)
        ax.axhline(1,color='#dde4ee',lw=.9,zorder=-1)
        ax.set_xlim(-110,145)
        ax.set_ylim(.4,1.7)
        ax.set_yticks([.5,1.,1.45])
        ax.set_xticks([-100,0,100])
        ax.tick_params(length=0,pad=6,labelsize=9,colors=fg)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f'Drop {i+51}',loc='left',fontsize=11,color=fg,weight='bold')
    fig.text(.037,.929,'Stronger color brings the apparent size closer',fontsize=20,color=fg,weight='bold')
    fig.text(.037,.872,'The same twelve detections still exceed the size limit only in the recorded data. All eight reconstructions use the original simulated mount.',fontsize=11,color=fg)
    fig.text(.022,.502,'Radius relative to held reference',color=fg,rotation=90,ha='center',va='center',fontsize=11)
    fig.text(.526,.09,'Side camera host stamp from activation (ms)',color=fg,ha='center',fontsize=10)
    fig.legend([Line2D([],[],lw=2.5,color=c) for c in palette],
               ['Desk 65 observation','Original simulation','Stronger color','Stronger color and partial grip'],
               ncol=4,loc='lower center',bbox_to_anchor=(.524,-.004),frameon=False,labelcolor=fg)
    fig.savefig(ROOT/'radius.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    main()
