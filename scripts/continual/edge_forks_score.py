"""CL1452. Identify vulnerable public pitch reads, then grade paired rollouts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import edge_forks as run, pitch_coast_score as coast
from .edge_forks import ROOT
from .pitch_coast_score import base


def scores(contacts):
    times = []
    for c in contacts[1:]:
        if c['speed']<=.05 or c['rise']<.045:
            break
        times.append(c['time'])
    return times


def signal(t):
    return any(p and abs(p['y']+.010)>.076 for p in t['obs']['samples'])


def risk(r):
    tr = r['trace']
    hits = scores(r['contacts'])
    i = next((i for i,t in enumerate(tr) if signal(t)),None)
    if i is None:
        return None
    j = next((j for j in range(i,len(tr)) if tr[j].get('renewed')),None)
    def ahead(k):
        return [] if k is None else [c-tr[k]['obs']['now'] for c in hits if c>tr[k]['obs']['now']+1e-9]
    return dict(seed=r['seed'],alert=i,eligible=j,original=len(hits),at_alert=ahead(i),at_decision=ahead(j))


def audit(rows,mode):
    """Verify each reference, including the unaltered earlier offers, via Python."""
    final = rows[-1]['trace']
    target = {id(t) for t in final}
    current = False
    class Alert(base.screen.Clock):
        def __init__(self):
            super().__init__()
            self.past = False

        def read(self,t):
            nonlocal current
            self.past |= signal(t) if id(t) in target else coast.outside(t['obs'])
            current = self.past
            return super().read(t)
    raw = base.follow
    def follow(model,clock,body,u,v,ratio,speed):
        return coast.slow(v) if current else raw(model,clock,body,u,v,ratio,speed)
    with (patch.object(base.screen,'Clock',Alert),patch.object(base,'follow',follow),
          patch.object(base.player,'MODE','frozen' if mode=='frozen' else 'local')):
        base.check(rows,3,None)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(run.__file__).with_suffix('.cjs')}
    def read(folder,panel,mode,g):
        path = folder/panel/mode/'local'/f'part-{g}.json.gz'
        files.add(path)
        return json.loads(gzip.decompress(path.read_bytes()))
    results = {}
    for folder in (base.ROOT,coast.ROOT):
        src = folder/'results.json'
        meta = json.loads(src.read_text())
        files.update({src,*map(Path,meta['pins'])})
        items = []
        for panel in base.PANELS:
            for mode in base.MODES:
                for g in range(4):
                    rows = read(folder,panel,mode,g)
                    for r in rows[:8]:
                        item = risk(r)
                        if item and item['at_alert']:
                            items.append(dict(item,panel=panel,mode=mode,group=g,offer=r['offer']))
        results[folder.name] = items
        print(folder.name,sum(len(i['at_alert']) for i in items),sum(len(i['at_decision']) for i in items))
    jobs = {(i['panel'],i['mode'],i['offer']):i for i in items if i['at_decision']}
    assert all(i['group']==3 for i in items if i['at_decision']) and set(jobs)==set(run.JOBS)
    comparisons = []
    for slot,key in enumerate(run.JOBS):
        p,m,j = key
        rows = read(ROOT/str(slot),p,m,3)
        reference = read(coast.ROOT,p,m,3)
        assert len(rows)==j+1 and rows[:-1]==reference[:j]
        x,y = rows[j],reference[j]
        assert x['seed']==y['seed']==jobs[key]['seed']
        audit(rows,m)
        first = base.first_change(x,y)
        if first is not None:
            assert first>=jobs[key]['eligible']
        def brief(r):
            return [[c[k] for k in ('time','speed','rise')] for c in r['contacts']]
        a,b = [len(scores(r['contacts'])) for r in (x,y)]
        assert b==jobs[key]['original']
        entry = dict(seed=x['seed'],panel=p,mode=m,first=first,biased=a,nominal=b,
                     changed=brief(x),reference=brief(y))
        comparisons.append(entry)
        print(p,m,x['seed'],first,b,a)
    out = dict(screen=results,comparisons=comparisons,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
