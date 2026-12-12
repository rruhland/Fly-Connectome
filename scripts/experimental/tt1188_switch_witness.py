"""Independent command replay and human-comparable timing for both partner pilots."""
from pathlib import Path
import sys
import numpy as np
from . import tt1187_switch_games as N,tt1190_human_cadence as H,tt462_streak_witness as W
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1188_switch_witness')
G = N.G


def replay(a,pt,opening):
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    contacts = []
    tape = np.asarray(pt['actions'])
    assert np.max(abs(tape))<=.8 and np.max(abs(tape[:,5]))<1.e-10
    with W.contact_observer(a,contacts):
        for i,u in enumerate(tape):
            _,_,end,cap,_ = a.exchange(u,W.motor.MP.FAR_COMMAND)
            assert not cap and end==(i+1==len(tape))
    assert len(contacts)==sum(e['kind']=='contact' for e in a.events)
    assert all((v['side']==-1)==(v['player']==W.CARRIAGE) for v in contacts)
    assert digest_json(a.events)==digest_json(pt['events'])
    assert digest_json(a.point_placements())==digest_json(pt['placements'])
    stats = W.native_stats(a.events)
    result = W.validate_record(dict(stats=stats),pt,opening)
    return dict(stats=stats,count=result,steps=len(tape),contacts=len(contacts),
                placements=digest_json(pt['placements']),events=digest_json(a.events))


def run(label):
    ROOT.mkdir(exist_ok=True)
    mod,ctx = dict(mixed=(N.L,N.T.course),switch=(N,N.course))[label]
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    report = _read(mod.ROOT/'prior.json')
    points = []
    cadence = []
    with (G.S.C.speed.fast_court(),W.court(ready) as (a,_),ctx(a),
          G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i,h in enumerate(report['files']):
            f = mod.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            count = 0
            for pt in g['points']:
                record = replay(a,pt,count)
                count = record['count']['closing']
                points.append(dict(i=i,source=h,**record))
            assert count==g['returns'] and points[-1]['count']['reason']=='arm_fault'
            cadence.extend(H.simulation_windows(g))
    assert sum(r['stats']['near'] for r in points)==report['stats']['total']
    result = dict(protocol=_hash(mod.PLAN),source=_hash(mod.ROOT/'prior.json'),
        checker=_hash(Path(__file__)),points=points,steps=sum(r['steps'] for r in points),
        contacts=sum(r['contacts'] for r in points),timing=H.summarize(cadence))
    _write(ROOT/f'{label}.json',result)
    print(label,result['steps'],result['contacts'],result['timing'])


if __name__=='__main__':
    run(sys.argv[1])
