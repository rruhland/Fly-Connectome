"""CL586. Verify restored prefixes and identify persistent initial losses."""
from pathlib import Path
import sys
from . import paired_rosters as roster,return_pace as recent
from .paired_rosters import ROOT,worker,digest


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(roster.__file__),Path(recent.__file__)}
    train = worker.training(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        cpu += worker._read(ROOT/f'cuts-{slot}.json')['cpu']
        for s,p,t,j,r,_ in roster.cases(slot,files):
            uid = p['card']['id']
            u = roster.command(train,p,t,r)
            rows.append(dict(panel=slot//2,game=int(s['index'][0]),id=uid,leg=j,tick=t,
                      key=r['choice']['key'],paid=p['placements']['delivered'][j]['near_landed']))
    totals = []
    for i in range(2):
        group = [r for r in rows if r['panel']==i]
        assert len({(r['game'],r['leg']) for r in group})==len(group)
        totals.append([len(group),sum(v['paid'] for v in group)])
    assert totals==[[122,98],[66,42]]
    common = {r['game'] for r in rows if r['panel']==1 and not r['leg'] and not r['paid']}
    assert len(common)==5
    path = recent.ROOT/'results.json'
    files.add(path)
    controls = worker._read(path)['stats']
    for k in recent.ROLES:
        common &= {i for i,n in enumerate(controls[k]['scores']) if not n}
    ids = [r['id'] for r in rows if r['panel']==1 and not r['leg'] and r['game'] in common]
    print(totals,ids,cpu)
    worker._write(ROOT/'results.json',dict(rows=rows,cpu=cpu,totals=totals,persistent=ids,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
