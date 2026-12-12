"""Reissue TT1203 paired games, including one replacement serve."""
from pathlib import Path
from types import SimpleNamespace
import sys
from . import tt1188_switch_witness as W,tt1203_fresh_switch as T
from . import tt1183_switch_reach as R
from .tt4_transfer_trial import _hash,_write,_read

ROOT = Path('artifacts/tt1204_fresh_witness')


def run(role):
    assert role in T.ROLES
    ROOT.mkdir(exist_ok=True)
    ready = _read(T.G.S.C.NEAR.source.PLAN)['ready']
    ref = _read(T.ROOT/f'{role}.json')
    assert _hash(T.ROOT/f'{role}.json')==_read(T.ROOT/'summary.json')['reports'][role]['digest']
    records,spans,misses,blocked = [],[],[],[]
    with (T.G.S.C.speed.fast_court(),W.W.court(ready) as (a,_),T.N.course(a),
          T.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i,h in enumerate(ref['files']):
            f = T.ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            T.N.S.check_game(g)
            count = 0
            for j,pt in enumerate(g['points']):
                item = W.replay(a,pt,count)
                count = item['count']['closing']
                records.append(dict(i=i,point=j,source=h,**item))
                for d in pt['placements']['delivered']:
                    if d['near_contact'] or not d['leg']:
                        continue
                    t = d['near_bounce']['time']
                    end = next(ev for ev in pt['events'] if ev['kind']=='point')
                    if t==end['time'] and end['reason']=='fixture_contact':
                        fixture = next(ev['collider'] for ev in pt['events']
                            if ev['kind']=='fixture_contact' and ev['time']==t)
                        blocked.append(dict(game=i,point=j,leg=d['leg'],collider=fixture,
                                            retained=pt['closing_count']))
                        continue
                    row = next(r for r in R.incoming.incoming(pt) if r['leg']==d['leg'])
                    misses.append(dict(row,game=i,point=j))
            assert count==g['returns'] and records[-1]['count']['reason']=='arm_fault'
            spans.extend(W.H.simulation_windows(g))
    atlas = SimpleNamespace(atlas=R.switch.reach.load_atlas())
    checks = []
    for row,(path,dx,dv) in zip(misses,R.incoming.paths(misses) if misses else [],strict=True):
        proof = R.switch.certificate(atlas,path)
        checks.append(dict(game=row['game'],point=row['point'],leg=row['leg'],proof=proof,dx=dx,dv=dv))
    stats = dict(controls=sum(r['steps'] for r in records),points=len(records),
                 contacts=sum(r['contacts'] for r in records),timing=W.H.summarize(spans),
                 blocked=blocked,misses=len(checks),supported=sum(c['proof'] is not None for c in checks))
    _write(ROOT/f'{role}.json',dict(protocol=_hash(T.PLAN),checker=_hash(Path(__file__)),
                 records=records,stats=stats,untouched=checks))
    print(role,stats)


if __name__=='__main__':
    run(sys.argv[1])
