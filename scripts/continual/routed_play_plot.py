"""CL1715. Compare actions at the first restoration and paired landing speed."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import routed_play_score as check
from .routed_play_score import ROOT,read,src,sim,gate


def compare():
    files = [ROOT/'results.json',Path(__file__),Path(check.__file__),Path(sim.__file__)]
    data = json.loads(files[0].read_bytes())
    assert src.pins(list(map(Path,data['pins'])))==data['pins']
    rows = []
    for g in range(4):
        files.extend([sim.path(g,k) for k in ('route','recent')])
        a,b = [read(f) for f in files[-2:]]
        for i,(r,z) in enumerate(zip(a[:-1],b[:-1],strict=True)):
            if i<4:
                for x,y in zip(r['trace'],z['trace'],strict=True):
                    assert all(x[f]==y[f] for f in ('issued','obs','encoder','measured'))
                continue
            pairs = list(zip(r['trace'],z['trace'],strict=True))
            changed = [x['obs']['now'] for x,y in pairs if x['issued']!=y['issued']]
            if i==4:
                assert r['contacts'][0]==z['contacts'][0]
                assert r['prefix']==z['prefix']
                assert all(x['obs']==y['obs'] and x['encoder']==y['encoder'] for x,y in pairs
                           if x['obs']['now']<=changed[0])
            early = [x for x in r['trace'] if x['started']][0]['assignment']
            h,j = r['contacts'][1],z['contacts'][1]
            assert changed and changed[0]<min(h['time'],j['time'])
            delta = np.array([np.subtract(x['issued'],y['issued']) for x,y in pairs
                              if x['obs']['now']<min(h['time'],j['time'])])
            rows.append(dict(seed=r['seed'],offer=i,p=early,changed=changed[0],
                   lead_ms=(min(h['time'],j['time'])-changed[0])*1e3,
                   peak_counts=float(abs(delta).max()/gate.STEP),
                   speed_mm_s=[1000*h['speed'],1000*j['speed']],rise_mm=[1000*h['rise'],1000*j['rise']],
                   hits=[check.score.count(row,45) for row in (r,z)]))
    return dict(rows=rows,pins=src.pins(files))


def draw():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'CL1715','font.size':10})
    data = json.loads((ROOT/'results.json').read_bytes())
    fig,(a,b) = plt.subplots(1,2,figsize=(10.8,4.4),gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.08,right=.97,top=.71,bottom=.26,wspace=.24)
    fig.text(.04,.918,'Remembering the arm improved forecasts but cost one powered hit',size=15,weight='bold')
    fig.text(.04,.844,'24 simulated drops across four setups. Each arm changed its response after two drops and returned to its initial response after four.')
    a.set_title('First five intervals  ·  prediction error in counts',loc='left',size=11,weight='bold',pad=12)
    b.set_title('Powered hits per two-drop phase',loc='left',size=11,weight='bold',pad=12)
    a.axvspan(2.5,4.5,color='#eff2f4')
    for i,(k,label,c) in enumerate([('prior','One shared estimate','#ab4d24'),('recent','Latest only','#688198'),
                                      ('route','Memory bank','#006861')]):
        x = np.arange(1,7)
        y = data['forecast'][k]['5']['offers']
        a.plot(x,y,color=c,lw=2.2,marker=('s','^','o')[i],markersize=6,label=label,ls='--' if i==1 else '-')
        bars = b.bar(np.arange(3)+.26*(i-1),data['stats'][k]['main']['phases'],width=.24,color=c)
        b.bar_label(bars,padding=2,size=9)
    a.set(xticks=x,ylim=(0.,2.62),yticks=np.arange(0.,2.6,.5),xlabel='Drop within setup')
    b.set(xticks=np.arange(3),xticklabels=['Original','Changed','Restored'],ylim=(0,12),yticks=np.arange(0,13,3))
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d4dbdb',linewidth=.7)
    a.legend(ncols=3,loc='lower left',bbox_to_anchor=(-.13,-.465),frameon=False)
    fig.text(.04,.017,'Forecasts use identical recorded commands. Scores use each controller’s own camera feedback. Latest and memory tied on every drop.',size=9)
    f = ROOT/'restoration.svg'
    fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(line.rstrip() for line in f.read_text().splitlines())+'\n')


if __name__=='__main__':
    t = process_time()
    d = compare()
    draw()
    for r in d['rows']:
        print(r['seed'],r['peak_counts'],round(r['lead_ms']),np.round(r['speed_mm_s'],1),r['hits'])
    with (ROOT/'restoration.json').open('x') as f:
        json.dump(dict(d,cpu=process_time()-t),f,allow_nan=False)
        f.write('\n')
