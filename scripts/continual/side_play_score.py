"""CL1794. Reconstruct every controlled drop and check the changed observations."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

if __name__=='__main__':
    sys.setrecursionlimit(6500)

from . import side_play as study
from .side_play import ROOT,ROLES,cpu,digest
from .travel_play import old,trial
from .gap_cost_score import archive,check,pair,src,prior


def compare(old,new,ledger):
    for k in ('warm','idle','prefix','angle','level','release_z','local_body'):
        assert old[k]==new[k]
    marks = [r for r in ledger if r.get('measured')]
    trace = new['trace']
    changed = next((k for k,(a,b) in enumerate(zip(old['trace'],trace,strict=True))
                    if a['issued']!=b['issued']),None)
    if not marks:
        assert old==new
    for m in marks:
        assert m['received']-m['stamp']>=.009 and m['data']['mark'] is not None
        t = next(j for j,a in enumerate(trace) if a['obs']['now']>=m['received']-1.e-9)
        assert t>0 and trace[t-1]['started'] and not trace[t-1]['stopped']
        assert m['data']['mark']['center']==m['measured'][:2]
        j = next(j for j,x in enumerate(new['detections']) if x['gate']['stamp']==m['stamp'])
        assert new['detections'][j]['ball']==m['measured']
        if m is marks[0]:
            assert old['trace'][:t]==trace[:t]
            assert old['detections'][:j]==new['detections'][:j]
            assert old['detections'][j]['ball'] is None
            assert old['detections'][j]['gate']['stamp']==m['stamp']
            assert changed is None or changed>=t
    return dict(changed=changed,marks=marks)


def grade(i,role,before,files,play,sim,constants):
    mode = 'prior' if i<24 else 'select'
    g = i//4%4
    with study.config(role,mode):
        r,proof,end,state = old.verify(i,mode,files)
        rec = json.loads((ROOT/role/f'cost-{mode}-{i}.json').read_bytes())
        changes = compare(before,r,rec['ledger'])
        for m in changes['marks']:
            assert study.offer(m['data'],role)==m['measured']
        if i>=24:
            assert r['level'] is None and not any(t['started'] for t in r['trace'])
            return dict(proof=proof,**changes)
        p = old.mechanics(i,r,constants)
        with trial.config(i):
            item, = check.compare(g,dict(prior=[r]),dict(prior=end))
        item['prior'].update(prior.check_motor(i,'prior',r,p,state,None,play,sim))
        return dict(proof=proof,summary=compact(item['prior']),**changes)


def compact(row):
    return dict(n=row['hits'],height=row['heights'],high=row['high'],floor=row['floor'],
                strong=row['strong'],motion=row['full_motion'],expiry=row['expiry'],
                rise=row['rise'],contacts=row['contacts'],phases=row['phases'],
                high_phases=row['high_phases'],tail=row['post_expiry'])


def block(a):
    start = cpu()
    files = [*study.inputs(),Path(__file__),Path(pair.__file__),Path(old.__file__)]
    constants = archive.sim.constants()
    rows = []
    source = study.study.ROOT
    path = source/f'check-{a}.json.gz'
    files.append(path)
    history = pair.read(path)
    assert src.pins(list(map(Path,history['pins'])))==history['pins']
    with pair.runtime() as (play,sim):
        for i,old_item in enumerate(history['rows'],a):
            name = f'{"prior" if i<24 else "select"}-{i}.json.gz'
            files.append(source/name)
            ref, = pair.read(source/name)
            r = dict(i=i,seed=ref['seed'])
            if i<24:
                r['original'] = compact(old_item['prior'])
            for role in ROLES:
                r[role] = grade(i,role,ref,files,play,sim,constants)
            r['same'] = pair.read(ROOT/'rest'/name)==pair.read(ROOT/'moving'/name)
            rows.append(r)
            print(i,[r[k]['summary']['n'] for k in ROLES] if i<24 else 'hold',r['same'],flush=True)
    assert len(rows)==4
    data = dict(rows=rows,cpu=cpu()-start+sum(r[k]['proof']['cpu'] for k in ROLES for r in rows),
                pins=src.pins(files))
    with (ROOT/f'checks-{a}.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()).encode(),mtime=0))


if __name__=='__main__':
    for a in range(0,28,4):
        if not (ROOT/f'checks-{a}.json.gz').exists():
            block(a)
