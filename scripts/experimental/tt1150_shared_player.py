"""RGB parity and one-player switching with a fixed set of moving optics."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import so101_shared_camera as api,tt1145_unseen_dynamics as U
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,B,H,D,W = U.J,U.B,U.H,U.D,U.W
C = H.C
ROOT = Path('artifacts/tt1150_shared_player')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(U.PLAN)
    files = [Path(__file__),Path(U.__file__),Path(api.__file__),Path(api.so101_online.__file__),
             U.PLAN,api.so101_online.DEFAULT,H.PLAN]
    for view in p['views']:
        f = U.ROOT/f'{view}-geared-0.json.gz'
        a = U.ROOT/('audit-'+f.name)
        assert _read(a)['source']==_hash(f)
        files.extend((f,a))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],views=p['views'],starts=_read(H.PLAN)['test'],
        method='TT1059 historical starts with long TT1110 calibration, '
        'two-return cap each. First table episode then TT1145 first geared '
        'drop then save, reload and resume table. No ground truth or '
        'referee coaching as input, only RGB, q, reference and public '
        'table outcomes. Same lenses throughout. Compare against a '
        'branch skipping the drop on the second table start. Require '
        'identical table memory, commands, frames, events and outcome. '
        'Also require identity of all RGB, commands and physics against '
        'the independently scored TT1145 movement and nonzero updates.'))


def table(m,venue,i):
    a,renderer,_,_,_,(stride,low,high) = venue
    pt = C.point(i)
    events,actions = [],[]
    rgb = sha256()
    ref = np.asarray(_read(C.S.C.NEAR.source.PLAN)['ready'])
    score = 0
    with C.S.C.NEAR.local.partner.enabled([]):
        m.begin('table')
        a.launch(pt['shot'],card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        for t in range(a.max_steps):
            frames = None
            if t%2==0:
                frames = C.capture(renderer) if m.left is not None else dict(wrist=a.render_wrist())
                for v in frames.values():
                    rgb.update(v.tobytes())
            u = m.step(frames,a.joints.copy(),ref)
            actions.append(u.tolist())
            end,cap,info = C.O.advance(a,u)
            assert not cap
            ref = np.clip(ref+stride*u,low,high)
            for e in info['events']:
                if e['kind']=='legal_return':
                    side = int(e['side'])
                    m.on_return(side)
                    events.append([t,side])
                    score += int(side==1 and len(events)>1)
            if end or score>=2:
                break
        else:
            raise RuntimeError('Nonterminal point')
        if end and m.table.waiting:
            m.on_arm_failure()
        assert score==max(0,sum(s==1 for t,s in events)-1)
    return dict(source=i,actions=actions,rgb=rgb.hexdigest(),events=digest_json(a.events),
                awards=events,score=score,capped=score==2)


def bounce(m,w,record):
    t = record['trial']
    m.begin('bounce')
    w.reset(t['seed'])
    rgb = sha256()
    for j in range(t['ticks']):
        frames = w.rgb()
        for v in frames.values():
            rgb.update(v.tobytes())
        u = m.step(frames,w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy())
        assert u.tolist()==t['actions'][j]
        if w.step(u):
            assert j+1==t['ticks']
    out = w.record()
    assert rgb.hexdigest()==t['rgb_sha256']
    assert all(out[k]==v for k,v in t.items() if k not in ('observed','rgb_sha256'))
    assert m.bounce.state()==record['after'] and record['after']['trials']>0
    return dict(controls=t['ticks'],rgb=rgb.hexdigest(),score=t['score'],updates=m.bounce.trials)


def run(view,slot):
    p = _read(PLAN)
    assert view in p['views'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        w = D.make_world('geared',view=view)
        try:
            U.configure(w,venue)
            rig = venue[3]
            def player(checkpoint=None):
                return api.CameraPlayer(H.initial(rig.wrist),w.limits,W.CENTER,W.RISE,
                    left=rig.fixed['left'] if view=='hybrid' else None,checkpoint=checkpoint)
            m = player()
            first,second = p['starts']
            a = table(m,venue,first)
            start = m.checkpoint()
            print(view,'table',a['score'],flush=True)
            drop = bounce(m,w,_read(U.ROOT/f'{view}-geared-0.json.gz'))
            print(view,'bounce',drop,flush=True)
            f = ROOT/f'{view}-memory.json.gz'
            m.save(f)
            m = player(f)
            assert m.table.checkpoint()==start['table']
            prior = m.bounce.state()
            back = table(m,venue,second)
            ref = player(start)
            control = table(ref,venue,second)
            assert back==control and m.table.checkpoint()==ref.table.checkpoint()
            assert prior==m.bounce.state() and ref.bounce.trials==0
            print(view,'revisit',back['score'],len(back['actions']),flush=True)
            _write(ROOT/f'{view}.json.gz',dict(protocol=_hash(PLAN),memory=_hash(f),
                first=a,bounce=drop,revisit=back,control=control))
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
