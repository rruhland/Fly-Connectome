"""CL1650. Prepare from the public award on the other 42 openings."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import award_pan as pan
from .award_pan_capture import PANELS, cpu, digest, pins, history
from .table_context import ASSIGN

ROOT = Path('artifacts/cl1650_pan_transfer')
LOCK = '6530f3f4ef04ea1ef80452459a876742ba7b245dc7d9e92f69ae9427f4abd926'
BASE = {914:'cl917_stroke_attribution',1102:'cl1107_swing_join'}


def cases():
    assert digest(ROOT/'PROTOCOL.md')==LOCK
    for panel,path in PANELS.items():
        games = history.load(path)['games']
        assert len(games)==24
        for i,g in enumerate(games):
            if (panel,i) in ASSIGN:
                continue
            p, = g['points']
            r = g['requests'][1]
            cue = r['tick']
            _,award = [t for t,o in enumerate(p['obs'][:cue]) if o[0]]
            assert g['complete'] and not np.any(p['actions'][award:cue]) and 0<cue-award<=60
            yield panel,i,p,r,award


def baseline(files):
    result = {}
    for panel,root in BASE.items():
        for slot in range(4):
            path = ROOT.parent/root/f'cuts-{slot}.npz'
            manifest = path.with_suffix('.json')
            files.update((path,manifest))
            assert digest(path)==json.loads(manifest.read_bytes())['pins'][str(path)]
            with np.load(path) as d:
                for n,(i,j,t) in enumerate(d['index']):
                    if j!=1 or panel==914 and i<24:
                        continue
                    assert not d['received'][n] and not d['latch'][n]
                    key = (panel,int(i%24),int(t))
                    assert key not in result
                    result[key] = {k:d[k][n] for k in ('q','prev','ref','state')}
    assert len(result)==48
    return result


def play(arena,w,long,motor,p,award,cue,d):
    arena.launch(p['shot'],card=p['card'])
    arena.partner.reset(seed=p['card']['seed'])
    tape = np.array(p['actions'][:cue])
    width = min(cue-award,pan.WIDTH)
    tape[award:award+width,:5] = pan.pulse(d,motor.limits)[:width]
    qlog = []
    for j,u in enumerate(tape):
        last = arena.joints.copy()
        if j<=award:
            assert last[:5].tolist()==p['obs'][j][2]
        if j>=award:
            qlog.append(last[:5])
        assert max(abs(u))<=.8 and not u[5]
        _,_,done,limit,_ = arena.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not (done or limit)
    events = [e for e in p['events'] if e['step']<=cue]
    assert w.digest_json(arena.events)==w.digest_json(events)
    ref = arena.data.ctrl[arena._arm_ids[1][2]].copy()
    q = arena.joints.copy()
    expected = p['obs'][cue][3]+motor.limits[0,:5]*tape[award:,:5].sum(0)
    np.testing.assert_allclose(ref[:5],expected,rtol=0.,atol=1.e-10)
    args = (np.zeros_like(motor.actor.gain),q,last,ref,motor.limits[0])
    cut = long.P.cache._Cut.capture(arena,args)
    assert not cut.received and not long.P.V.table_contact(events,cue)
    return dict(state=cut.state,q=q,prev=last,ref=ref,before=np.array(qlog))


def main():
    dest = ROOT/'cuts.npz'
    assert not dest.exists()
    files = {Path(__file__),Path(pan.__file__),Path(history.experiment.__file__),
             ROOT/'PROTOCOL.md',*PANELS.values()}
    base = baseline(files)
    roster = list(cases())
    assert len(roster)==42
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as rival
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as capture_module

    stock = capture_module.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files.add(plan)
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,
                 capture_module,history,long,long.P.cache,long.P.V,pan.meeting,pan.meeting.motor))
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        motor = long.P.T.motor('prior')
        for panel,i,p,r,award in roster:
            cue = r['tick']
            for d in pan.OFFSETS:
                if d:
                    cut = play(a,w,long,motor,p,award,cue,d)
                else:
                    cut = base[panel,i,cue]
                    np.testing.assert_array_equal(cut['q'][:5],p['obs'][cue][2])
                    cut['before'] = np.array([o[2] for o in p['obs'][award:cue]])
                cut['before'] = np.pad(cut['before'],((0,60-cue+award),(0,0)))
                rows.append(dict(cut,id=p['card']['id'],panel=panel,game=i,start=award,cue=cue,offset=d))
            print(panel,i,len(rows),round(cpu(),2),flush=True)
    with dest.open('xb') as out:
        np.savez_compressed(out,**{k:np.stack([x[k] for x in rows]) for k in rows[0]})
    with (ROOT/'capture.json').open('x') as out:
        json.dump(dict(pins=pins(files|{dest}),cpu=cpu()),out,indent=2)
        out.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
