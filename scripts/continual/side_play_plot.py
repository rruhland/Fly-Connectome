"""CL1794. Visualize paired scores and one actual measured arm trajectory."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('artifacts/cl1794_side_play')
INK = '#152e40'
TEAL = '#00776d'
GRAY = '#6a7788'
ORANGE = '#b04b18'


def figure():
    data = json.loads((ROOT/'results.json').read_bytes())['stats']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#afc2cd',
                         'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlecolor':INK})
    fig,(top,low) = plt.subplots(2,1,figsize=(10.6,7.4),gridspec_kw=dict(height_ratios=[.93,1.12]))
    fig.subplots_adjust(left=.094,right=.966,bottom=.122,top=.81,hspace=.67)
    fig.text(.062,.936,'What changed when the side camera saw the ball again',fontsize=18,weight='bold')
    fig.text(.062,.886,'Six simulated setups  /  Four drops each  /  All 24 original conditions retained',color=GRAY,fontsize=11)
    top.set_title('Every previously blank drop reached two powered lifts',fontsize=12,pad=13)
    x = np.arange(24)+1
    for i in range(0,24,8):
        top.axvspan(i+.5,i+4.5,color='#eef4f6',lw=0)
    top.bar(x,data['moving']['scores'],width=.63,color=TEAL,label='With recovery  ·  43')
    top.scatter(x,data['original']['scores'],s=55,c=INK,marker='_',lw=2.8,zorder=4,label='Original  ·  31')
    top.scatter([24],[0],s=47,facecolors='none',edgecolors=ORANGE,lw=2,zorder=5,label='Resting size alone fell short')
    top.set(xlim=(.5,24.5),ylim=(-.27,3.7),yticks=range(4),xticks=x,ylabel='Powered lifts',xlabel='Drop number')
    top.tick_params(length=0)
    top.legend(frameon=False,ncol=3,bbox_to_anchor=(.5,1.035),loc='upper center',fontsize=9)
    low.set_title('Drop 24   /   The second recovered mark let the shoulder keep moving',fontsize=12,pad=14)
    root = ROOT.parent/'cl1784_travel_play'
    for path,label,color,width in [(ROOT/'moving','Moving size estimate',TEAL,2.2),
                                   (root,'Original and resting size',GRAY,1.7)]:
        row, = json.loads(gzip.decompress((path/'prior-23.json.gz').read_bytes()))
        trace = row['trace'][15:]
        y = [t['measured'][1]-trace[0]['measured'][1] for t in trace]
        low.plot(np.arange(len(y))/30,y,label=label,c=color,lw=width)
    low.set(xlim=(0.,1.35),xlabel='Seconds after release',ylabel='Shoulder change (degrees)')
    low.grid(axis='y',alpha=.16)
    low.legend(frameon=False,fontsize=9,loc='lower left')
    for t,label in [(9/30,'Camera read'),(.558,'Lift 1'),(.872,'Lift 2'),(1.167,'Descending')]:
        color = ORANGE if label=='Descending' else INK
        low.axvline(t,color=color,alpha=.47,ls=':',lw=1.25)
        low.text(t+.012,.94,label,color=color,transform=low.get_xaxis_transform(),fontsize=8.7)
    fig.text(.064,.021,'CL1794   •   Prior bounce practice   •   Rapid measured reversals rose from 11 to 32. No four-lift run.',color=GRAY,fontsize=9.5)
    return fig


if __name__=='__main__':
    figure().savefig(ROOT/'recovery.png',dpi=150)
