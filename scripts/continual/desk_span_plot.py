"""CL1546. Plot distances to each recording and assess dependence on individual rigs."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1546_desk_span')
KEYS = ('approach', 'drift_r', 'rise_r', 'interval_ms')


def error(x, y):
    return np.abs([x[k]-y[k] for k in KEYS]) / [.5, 1., 1., 32.]


def report(panel, real, name):
    valid = {int(k):v for k,v in panel['marks'][name].items() if v}
    group = {r['seed']:r['g'] for r in panel['rows']}
    by_setup, points = [], []
    for rid, r in real.items():
        by_setup.append([min((max(error(r,v)) for s,v in valid.items() if group[s]==g),
                             default=None) for g in range(4)])
        d, seed = min((max(error(r, v)), k) for k,v in valid.items())
        diff = error(r,valid[seed])
        points.append(dict(desk=rid, nearest=seed, distance=d, errors=diff.tolist(),
                           limiting=KEYS[int(diff.argmax())]))
        assert bool(panel['matches'][name]['links'][rid]) == bool(d<=1+1.e-8)
    a = np.array([[v is not None and v<=1+1.e-8 for v in row] for row in by_setup])
    sensitivity = {str(ms):sum(any(max(error(r,v)*[1.,1.,1.,32/ms])<=1+1.e-8
                          for v in valid.values()) for r in real.values()) for ms in (31,32,33)}
    assert sensitivity['32']==int(a.any(1).sum())
    return dict(tolerance_ms=sensitivity, points=points, by_setup=by_setup, matched=int(a.any(1).sum()),
                replicated=int((a.sum(1)>1).sum()),
                omitted=[int(np.delete(a,j,axis=1).any(1).sum()) for j in range(4)])


def draw(study):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans', 'text.color':'#173045', 'font.size':10})
    fig, axes = plt.subplots(1,2,figsize=(10.5,5.65), sharey=True)
    fig.subplots_adjust(left=.085, right=.97, top=.76, bottom=.20, wspace=.16)
    fig.text(.05,.918,'Which recorded flights did the simulation resemble?',
             fontsize=17, fontweight='bold')
    fig.text(.05,.864,'Nearest readable flight in 16 drops per condition. Filled markers meet all four tolerances.',
             fontsize=11)
    colors = ('#707888', '#117565')
    xmax = .5*np.ceil(2*max(row['distance']+.12 for group in study.values() for s in group.values() for row in s['points']))
    for ax, (clock, sets), title in zip(axes, study.items(), ('Even exposures','Stamp-locked exposures')):
        y = np.arange(8)
        ax.axvspan(0,1,color='#e6f3f0')
        ax.axvline(1,color='#64968e',lw=1)
        ax.set(xlim=(0,xmax), ylim=(7.6,-.6), yticks=y, yticklabels=[str(i) for i in range(51,59)])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.grid(axis='y',color='#e5e9ea',zorder=-1)
        ax.tick_params(axis='both', length=0, pad=5, labelcolor='#41556a',labelleft=True)
        ax.set_title(title,fontsize=12,fontweight='bold',pad=10)
        for i, d in enumerate(sets.values()):
            x = [row['distance'] for row in d['points']]
            assert max(x)<xmax
            ax.scatter(x,y+(i-.5)*.21,marker='o' if i else 'D',s=42 if i else 31,
                       facecolors=[colors[i] if v<=1+1.e-8 else 'white' for v in x],
                       zorder=4,edgecolors=colors[i],linewidths=1.4)
    handles = [Line2D([0],[0],marker=m,color=c,lw=0,label=title) for m,c,title in
               zip(('D','o'),colors,('Constant rebound (.62)','Varied rebound (.46 and .69)'))]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.04,.079),frameon=False,ncol=2)
    fig.text(.05,.047,'The x-axis shows the largest error as a multiple of its tolerance. Some misses exceed the timing tolerance by less than 1 ms.',fontsize=9)
    fig.savefig(ROOT/'distance.png',dpi=155)
    plt.close(fig)


def main():
    path = ROOT/'results.json'
    d = json.loads(path.read_bytes())
    study = {clock:{k:report(panel,d['real'],k) for k in ('constant','instant')}
             for clock,panel in d['panels'].items()}
    draw(study)
    for c,m in study.items():
        for k,s in m.items():
            print(c,k,s['matched'],s['replicated'],s['omitted'])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in (path, Path(__file__))}
    with (ROOT/'distance.json').open('x') as f:
        json.dump(dict(summary=study, pins=pins, cpu=process_time()), f, allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
