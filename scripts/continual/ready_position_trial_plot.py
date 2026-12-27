"""CL1705 descriptive check. Keep motions paired and show lift margins."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import ready_position_trial_score as score
from .ready_position_trial_score import ROOT,MODES,sim,src


def inspect():
    start = process_time()
    files = [Path(__file__),Path(score.__file__),ROOT/'results.json',Path(score.count.__code__.co_filename)]
    totals = json.loads((ROOT/'results.json').read_bytes())['stats']
    heights = np.arange(40,91)
    rows = []
    raw = {k:[] for k in MODES}
    for g in range(4):
        f = ROOT/f'check-{g}.json'
        files.append(f)
        rows.extend(json.loads(f.read_bytes())['rows'][:-1])
        for k in MODES:
            f = sim.path(g,k)
            files.append(f)
            raw[k].extend(score.read(f)[:-1])
    common = [r for r in rows if all(r[k]['end'] for k in MODES)]
    assert len(rows)==24
    records = {}
    for k in MODES:
        assert all(a['seed']==b['seed'] for a,b in zip(rows,raw[k],strict=True))
        n = np.array([[score.count(r,mm) for r in raw[k]] for mm in heights])
        assert np.array_equal(n[5],[r[k]['hits'] for r in rows])
        assert n[10].sum()==totals[k]['high']
        turns = np.array([[r[k]['full_motion'][m]['fast'] for r in rows] for m in ('issued','measured')])
        records[k] = dict(hits=n.sum(1).tolist(),powers=n[5].tolist(),
            turns=turns.reshape(2,4,6).sum(2).tolist(),
            **{v:np.percentile([r[k]['end'][v] for r in common],[50,90,100]).tolist()
                 for v in ('travel','excursion')})
        print(k,records[k]['hits'][::5],records[k]['turns'])
    return dict(seeds=[r['seed'] for r in rows],common=[r['seed'] for r in common],records=records,
                levels=[r['level'] for r in rows],heights=heights.tolist(),pins=src.pins(files),cpu=process_time()-start)


def draw(info):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'CL1705','font.size':10})
    fig,(left,right) = plt.subplots(1,2,figsize=(10,4),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(left=.08,right=.97,bottom=.21,top=.7,wspace=.31)
    fig.text(.04,.925,'Ready calibration preserved every powered score',fontsize=16,weight='bold')
    fig.text(.04,.855,'24 simulated releases across four setups. Both controllers earned 40 powered hits at the 45 mm criterion.',fontsize=10)
    left.set_title('Powered hits by required rise',loc='left',weight='bold',fontsize=11,pad=10)
    right.set_title('Rapid measured reversals',loc='left',weight='bold',fontsize=11,pad=10)
    x = np.arange(4)
    left.axvline(45,color='#9a9a9a',lw=1.3,ls=':')
    for i,(k,label,color) in enumerate([('prior','Original','#a34721'),('ready','Ready update','#006c67')]):
        s = info['records'][k]
        left.plot(info['heights'],s['hits'],lw=3-i,ls='--' if i else '-',color=color,label=label)
        bars = right.bar(x+(i-.5)*.36,s['turns'][1],width=.36,color=color)
        right.bar_label(bars,padding=2)
    left.set(xlabel='Minimum rise (mm)',ylim=(0,44),xlim=(40,90))
    left.legend(loc='lower left',frameon=False)
    right.set(xlabel='Setup',xticks=x,xticklabels=['1','2','3','4'],ylim=(0,8.5),yticks=[0,2,4,6,8])
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dedede',linewidth=.7)
    fig.text(.04,.04,'All active intervals. Total issued rapid reversals stayed at 14. The four fewer measured reversals came from setups 3 and 4.',fontsize=9)
    f = ROOT/'motion.svg'
    fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(line.rstrip() for line in f.read_text().splitlines())+'\n')


if __name__=='__main__':
    info = inspect()
    draw(info)
    with (ROOT/'motion.json').open('x') as f:
        json.dump(info,f,allow_nan=False)
        f.write('\n')
