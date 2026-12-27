"""CL1776. Show differences in the coupled first-drop scores and the physical rises."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .landing_exchange import ROOT


def main():
    rows = json.loads((ROOT/'visible.json').read_bytes())['rows']
    colors = ['#3a5678','#018476']
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.hashsalt':'cl1776','svg.fonttype':'none'})
    fig = plt.figure(figsize=(11,5.4),facecolor='#fafbf9')
    ink = '#1c2b43'
    fig.text(.05,.915,'Stronger contacts earned four extra lifts',fontsize=20,weight='bold',color=ink)
    fig.text(.05,.851,'24 simulated first attempts   /   Same count of consecutive 45 mm rises on every attempt',
             fontsize=12,color='#40536c')
    for x,title,col in [(.06,'Original',colors[0]),(.23,'Learned rates',colors[1])]:
        fig.text(x,.754,'●',color=col,fontsize=16)
        fig.text(x+.025,.755,title,color=ink,fontsize=11)
    ax = fig.add_axes([.055,.19,.425,.50],facecolor='none')
    for j,(k,title) in enumerate([('powers','Powered lifts'),('height','45 mm rises')]):
        for m,a in enumerate(('prior','active')):
            n = sum(r[a]['counts'][k] for r in rows)
            y = 2.3-1.45*j-.41*m
            ax.barh(y,n,height=.33,color=colors[m])
            if not m:
                ax.text(0,2.65-1.45*j,title,fontsize=11,color=ink)
            ax.text(n+.65,y,str(n),va='center',fontsize=11,color=colors[m],weight='bold')
    ax.set(xlim=(0,45),ylim=(0,3.05))
    ax.set_axis_off()
    ax = fig.add_axes([.592,.246,.35,.40],facecolor='none')
    fig.text(.56,.697,'Paddle speed at the decisive contact',fontsize=12,weight='bold',color=ink)
    ax.axvline(50,ls='--',color='#ad5229')
    changed = [r for r in rows if r['prior']['counts']['powers']!=r['active']['counts']['powers']]
    labels = []
    for j,r in enumerate(changed):
        n = r['prior']['counts']['powers']
        labels.append(str(r['seed']))
        v = [r[a]['evidence'][n][0] for a in ('prior','active')]
        ax.plot(v,[-j,-j],color='#bfcbd3',lw=3,zorder=2)
        for i,x in enumerate(v):
            ax.scatter([x],[-j],s=80,c=colors[i],zorder=4)
            ax.text(x,-j+.19,f'{x:.1f}',color=colors[i],ha='center',fontsize=10)
    ax.set(xlim=(-35,163),ylim=(-2.4,.52),xticks=[0,50,100,150],
           yticks=[-j for j in range(len(labels))],yticklabels=labels)
    ax.set_xlabel('Upward speed (mm/s)',color=ink)
    ax.tick_params(length=0,labelcolor=ink,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.05,.067,'A powered lift requires a rise of at least 45 mm and upward paddle speed above 50 mm/s (dashed line).',
             fontsize=10.5,color=ink)
    fig.savefig(ROOT/'contacts.svg',metadata={'Date':None})
    plt.close(fig)
    path = ROOT/'contacts.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


if __name__=='__main__':
    main()
