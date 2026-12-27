"""CL1831. Reissue the narrower observation from raw positions on each new history."""
from pathlib import Path
from unittest.mock import patch
from . import measured_gap_score as archived
import json

import numpy as np

from . import flight_narrow as study, load_play_score as review
from .flight_narrow import audit, base, player, old, ROOT, PANELS, active
from .load_play_score import src, pair, checkup


class StrictVision(archived.Vision):
    def observe(self,view,wrist):
        if view['ball'] and not audit.usable(view['ball'],self.lock):
            view = dict(view,ball=None)
        return super().observe(view,wrist)


def verify_packets(record,strict=True):
    motion = audit.measured_gap.Gap()
    earlier = False
    rejected, missing = [],[]
    packets = iter(record['detections'])
    for step in record['trace']:
        now = step['obs']['now']
        for q in step['obs']['samples']:
            d = next(packets)
            assert d['gate']['read']==now
            v = dict(ball=d['ball'],face=d['face'],stamp=d['gate']['stamp'])
            if v['ball'] and motion.lock is not None and not .65*motion.lock[2]<v['ball'][2]<1.45*motion.lock[2]:
                rejected.append(step['i'])
                if strict:
                    v['ball'] = None
            p = motion.position(v,d['wrist'],now,earlier)
            if strict and v['ball'] is None and d['ball'] is not None:
                motion.anchor = None
                motion.gaps = 0
            predicted = dict(y=p['y'],z=p['z'],t=v['stamp']+.5,vz=p['vz']) if p else None
            assert predicted==q,(record['seed'],step['i'],predicted,q)
            if earlier and not p:
                missing.append(step['i'])
        earlier = bool(step.get('choice'))
    assert not list(packets)
    return dict(rejected=rejected,missing=missing,bridge=len(motion.events))


def timing(r):
    v = r['trace']
    updates = [t for t in v if t.get('choice') and t['choice']['ratio']!=.55]
    start = next((t['i'] for t in v if t['started']),None)
    return dict(start=start,n=len(updates),at=updates[0]['i'] if updates else None,
                ratio=updates[0]['choice']['ratio'] if updates else None)


def compare(q,r):
    assert all(q[k]==r[k] for k in ('seed','prefix','warm','idle','angle','level','release_z','local_body'))
    a,b = q['trace'],r['trace']
    diff = [t['i'] for t,v in zip(a,b,strict=True) if t['issued']!=v['issued']]
    first = diff[0] if diff else None
    if first is not None:
        earlier = lambda z:[d for d in z['detections'] if d['gate']['read']<=first/30]
        assert earlier(q)==earlier(r)
    return dict(first=first,changes=len(diff),start=timing(q),end=timing(r))


def record(panel,i,role,files,constants,w,play,sim,config=study.config):
    j = study.key(panel,i)
    with config(panel,i):
        r,proof,end,state = old.verify(j,'active',files)
        assert not proof['removed']
        p = old.mechanics(j,r,constants)
        with patch.object(archived,'Vision',StrictVision):
            item = review.record(j,role,r,end)
        phase = checkup.check_motor(j,'active',r,p,state,w,play,sim)
        summary = base.compact(item,r,phase)
    return r,proof,summary


def original(panel,i,files):
    rate = 6 if panel=='1813' else 4
    root = base.ROOT if panel=='1813' else active.ROOT
    source = root/f'check-{i//rate}.json.gz'
    path = audit.paths()[panel][i]
    files.extend([source,path])
    data = pair.read(source)
    assert data['pins'][str(path)]==src.pins([path])[str(path)]
    sample = data['rows'][i%rate]
    q, = pair.read(path)
    assert q['seed']==sample['seed']
    return q,sample['active' if panel=='1813' else 'landing']


def one(panel,i,files,constants,w,play,sim):
    q,a = original(panel,i,files)
    before = verify_packets(q,False)
    proof = {}
    if before['rejected']:
        r,proof,b = record(panel,i,'strict',files,constants,w,play,sim)
    else:
        r,b = q,a
    after = verify_packets(r)
    diff = compare(q,r)
    assert diff['start']['start']==diff['end']['start']
    summary = dict(i=i,panel=panel,seed=q['seed'],level=q['level'],before=before,
                   after=after,ordinary=a,strict=b,proof=proof,**diff)
    if proof:
        print(summary['seed'],a['n'],b['n'],diff['first'],flush=True)
    return summary


def summarize(rows):
    groups = dict(all=rows,changed=[r for r in rows if r['proof']],
                  early=[r for r in rows if any(j-r['start']['start']<5 for j in r['before']['rejected'])],
                  weak=[r for r in rows if r['level']<.70],lively=[r for r in rows if r['level']>.70])
    groups.update({p:[r for r in rows if r['panel']==p] for p in PANELS})
    out = {}
    for name,s in groups.items():
        diff = [r['strict']['n']-r['ordinary']['n'] for r in s]
        out[name] = dict(count=len(s),gain=sum(max(d,0) for d in diff),loss=sum(max(-d,0) for d in diff),
                         displaced=sum(r['strict']['n']==0<r['ordinary']['n'] for r in s),
                         first=sum(r['first'] is not None for r in s),
                         **{k:base.total(s,k) for k in ('ordinary','strict')})
    return out


def main():
    files = [*study.inputs(),Path(__file__),*[Path(m.__file__) for m in (archived,review,pair,old,checkup,base.check)]]
    constants = old.archive.sim.constants()
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    with pair.runtime() as (play,sim):
        rows = [one(panel,i,files,constants,w,play,sim) for panel,paths in audit.paths().items()
                for i in range(len(paths))]
    assert [(r['panel'],r['i']) for r in rows if r['proof']]==study.rows()
    holds = []
    for i in range(48,52):
        p = base.source(i,'select')
        files.append(p)
        hold, = pair.read(p)
        assert not any(t['started'] for t in hold['trace'])
        holds.append(verify_packets(hold))
    assert not any(t['rejected'] for t in holds)
    stats = summarize(rows)
    cost = sum(r['proof'].get('cpu',0.) for r in rows)
    report = dict(rows=rows,stats=stats,holds=holds,cpu=pair.cpu()+cost,pins=src.pins(files))
    base.write(ROOT/'results.json.gz',report)


if __name__=='__main__':
    main()
