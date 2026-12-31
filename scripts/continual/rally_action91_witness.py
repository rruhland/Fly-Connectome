"""CL2091. Reproduce the archived command window and compare against the original game."""
import sys
from pathlib import Path
import numpy as np

from . import rally_action91_trial as first
from .rally_action91_trial import ROOT,trial

OUTPUT=ROOT/'witness.json'


def witness():
    from . import rival_symmetry_match as match
    files={Path(__file__),Path(first.__file__),ROOT/'TRANSFER.md'}
    rows=[]
    with match.native(files) as court:
        for (_,_,state),p,t,m,_ in first.records('reference',files):
            if not m['j'] or m['trial'].get('branch')!='wide':
                continue
            n = match.check_start(p,m,t)
            full = np.zeros((46,5))
            tape = full.copy()
            actions = np.array(p['actions'][t:t+46])[:,:5]
            full[:len(actions)] = actions
            tape[:n] = actions[:n]
            info = p['placements']['delivered'][m['j']]
            grades = court.run(state,{'short':match.env.fixed(tape),'whole':match.env.fixed(full)},heights=(0.,))
            a,b = [row['grades'][0] for row in grades.values()]
            k = [m['i'],m['p'],m['j']]
            row = dict(index=k,short=a,whole=b,hit=bool(info['near_contact']),win=info['near_landed'],n=n)
            rows.append(row)
            if any((r['hit'],r['win'])!=(row['hit'],row['win']) for r in [a,b]):
                print(row,flush=True)
    trial.save(OUTPUT,files,rows=rows)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    witness()
