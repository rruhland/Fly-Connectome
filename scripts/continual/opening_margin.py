"""CL1684. Recount both panels over a range of rise thresholds."""
import json
from pathlib import Path

from . import shared_opening_score as known, opening_replication as new
from .opening_replication import ROOT, src, score

LEVELS = list(range(40,61))
MODES = ('carry','reset','fixed')


def count(row,mm):
    stop = next((t['obs']['now'] for t in row['trace'] if t['stopped']),float('inf'))
    n = 0
    for c in row['contacts'][1:]:
        if c['time']>=stop or c['speed']<=.05 or c['rise']<mm/1000:
            break
        n += 1
    return n


def panel(sim,files):
    results = sim.ROOT/'results.json'
    files.extend([results,Path(sim.__file__)])
    report = json.loads(results.read_bytes())
    data = {}
    for mode in MODES:
        key = 'tree' if mode=='carry' and sim is new else mode
        paths = [sim.path(g,key) for g in range(4)]
        files.extend(paths)
        rows = [r for p in paths for r in score.read(p) if r['offer']!=8]
        assert len(rows)==24
        counts = [[count(r,mm) for r in rows] for mm in LEVELS]
        hits = list(map(sum,counts))
        first = [sum(v>0 for v in series) for series in counts]
        assert hits[5]==report['stats'][key]['hits'] and first[5]==report['stats'][key]['reached'][0]
        data[mode] = dict(counts=counts,hits=hits,first=first,seeds=[r['seed'] for r in rows])
    assert data['carry']['seeds']==data['fixed']['seeds']==data['reset']['seeds']
    return data


def plot(panels):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'CL1684','font.size':10})
    fig,axes = plt.subplots(2,2,figsize=(10,6.3))
    colors = ('#007661','#aa3e22','#455575')
    for col,(name,d) in enumerate(panels.items()):
        axes[0,col].set_title(name,loc='left',weight='bold',pad=13)
        for row,metric in enumerate(('first','hits')):
            ax = axes[row,col]
            ax.axvline(45,color='#8995a6',ls=':',lw=1.7)
            for k,c,style in zip(MODES,colors,('-','--',':')):
                ax.plot(LEVELS,d[k][metric],color=c,ls=style,lw=2.5,label=k.title(),marker='o',ms=3)
            ax.set_xticks([40,45,50,55,60])
            ax.set_xlim(39.7,60.3)
            ax.set_ylim((9,25) if row==0 else (19,34))
            ax.set_yticks([10,14,18,22,24] if row==0 else [20,23,26,29,32])
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#e1e6eb')
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5)
            if col==0:
                ax.set_ylabel('Drops with a first lift' if row==0 else 'Total powered hits',labelpad=10)
            if row:
                ax.set_xlabel('Minimum rise (mm)',labelpad=7)
    axes[0,0].legend(frameon=False,loc='upper right',bbox_to_anchor=(.978,.983),
                     bbox_transform=fig.transFigure,ncol=3)
    fig.text(.082,.937,'How much lift did memory add?',fontsize=17,weight='bold')
    fig.text(.082,.887,'24 simulated drops per panel. Dotted vertical lines mark the 45 mm scoring threshold.',fontsize=11)
    fig.subplots_adjust(left=.085,right=.976,bottom=.106,top=.77,hspace=.34,wspace=.12)
    fig.savefig(ROOT/'margins.svg',metadata={'Date':None})
    plt.close(fig)
    svg = ROOT/'margins.svg'
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))


def main():
    files = [Path(__file__),ROOT/'MARGINS.md']
    panels = {title:panel(sim,files) for title,sim in
              (('CL1680 · Development',known),('CL1684 · Replication',new))}
    for title,d in panels.items():
        for k,m in d.items():
            print(title,k,m['first'][::5],m['hits'][::5],min(m['first']),min(m['hits']))
    with (ROOT/'margins.json').open('x') as f:
        json.dump(dict(panels=panels,mm=LEVELS,pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')
    plot(panels)


if __name__=='__main__':
    main()
