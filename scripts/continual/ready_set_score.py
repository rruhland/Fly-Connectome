"""CL604. Disjoint practice and chronological reads before public outcomes."""
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import ready_set as job, response_window as practice, paired_rosters as cases
from .ready_set import ROOT,ROLES,Memory


def summary(rows):
    result = {}
    for k in ROLES:
        lost = [r['uid'] for r in rows if r['won'] and r['gaps'][k]>1.e-7]
        steep = [r for r in rows if not r['won'] and r['steep']]
        reached = [r['uid'] for r in steep if r['gaps'][k]<=1.e-7]
        result[k] = dict(lost=lost,reached=reached,steep=len(steep),
                         passed=len(lost)<=1 and len(reached)*2>=len(steep))
    return result


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',Path(practice.__file__),
             Path(cases.__file__),Path(cases.cuts.__file__),cases.ROOT/'results.json',
             practice.old.study.game.motor.BANK}
    limits = practice.old.study.game.motor.Motor(False).limits[:,:5]
    low = Memory(limits)
    targets,ids = [],set()
    for r in practice.examples(files,limits):
        if r['rescue']:
            ids.add(r['key'][1])
            targets.append(r['goals'][5])
            low.write(targets[-1],round(r['at'])-5-min(r['cue'],r['first']+2))
    bank = np.asarray(targets)
    assert bank.shape==(6,5)
    frozen = deepcopy(low)
    for slot in range(4):
        for _,p,saved in cases.cuts.points(slot,files):
            ids.add(p['card']['id'])
            for a in job.observed(p,saved):
                if a['won']:
                    frozen.write(a['goal'],a['end']-a['decision'])
    panels = []
    for panel in range(2):
        live = deepcopy(frozen)
        games = sorted([row for k in (2*panel,2*panel+1) for row in cases.points(k,files)],key=lambda r:r[0])
        rows = []
        assert len(games)==24
        for game,p,saved in games:
            assert p['card']['id'] not in ids
            for a in job.observed(p,saved):
                rows.append(dict(game=game,**job.score(a,bank,low,frozen,live)))
        scores = summary(rows)
        print(panel,len(rows),[(k,len(v['lost']),len(v['reached']),v['steep']) for k,v in scores.items()])
        panels.append(dict(rows=rows,summary=scores,final=live.read().tolist(),n=live.n))
    assert sum(len(p['rows']) for p in panels)==140
    result = dict(low=low.read().tolist(),frozen=frozen.read().tolist(),practice=frozen.n,
        panels=panels,passed=[k for k in ROLES if all(p['summary'][k]['passed'] for p in panels)],
        cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):cases.digest(f) for f in files})
    print(result['passed'],result['cpu'])
    cases.worker._write(ROOT/'results.json',result)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
