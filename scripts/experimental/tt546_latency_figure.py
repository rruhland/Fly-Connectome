"""Standalone descriptive latency CDFs from the actual paired physical receipts."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from .tt4_transfer_trial import _read
from .tt546_roi_course import ROOT


def main():
    dense={role:np.asarray([t for ident in (9899,7754)
        for t in _read(ROOT/'actual'/f'{ident}-{role}.json.gz')['timing']])*1000
        for role in ('full','roi')}
    stock={role:np.asarray(_read(ROOT/'stock-30hz'/f'{role}.json.gz')['timing'])*1000
           for role in ('full','roi')}
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True)
    for col,(label,data) in enumerate([('60 Hz stereo · two old points',dense),('30 Hz stereo · 23-return old point',stock)]):
        for row,(unit,index) in enumerate([('Process CPU',0),('Wall',1)]):
            ax=axes[row,col]
            for role,color in [('full','#687583'),('roi','#008a84')]:
                values=np.sort(data[role][:,index]);y=np.arange(1,len(values)+1)/len(values)
                ax.step(values,y,where='post',color=color,label='Original full' if role=='full' else 'Public ROI')
            ax.axvline(1000/60,color='#b66a35',linestyle='--',lw=1,label='16.67 ms control interval')
            ax.set_xscale('log');ax.set_xlim(1,500);ax.set_ylim(0,1.015)
            ax.set_xticks([1,5,10,16.67,50,100,500]);ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.grid(alpha=.18)
            if row==0:ax.set_title(label,fontsize=11)
            if col==0:ax.set_ylabel(unit+' cumulative fraction')
            if row==1:ax.set_xlabel('Actual full-control latency, ms (log scale)')
    axes[0,0].legend(loc='lower right',fontsize=8)
    fig.suptitle('Same actions and returns; faster photos, with remaining deadline spikes',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(ROOT/'latency-cdf.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
