"""Does a learned movement field transfer earlier if its demonstrations start earlier?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt929_slew_warning as Z
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

H = Z.H
B,D,O,C,S,P = H.B,H.D,H.O,H.C,H.S,H.P
V,U = B.V,B.U
ROOT = Path('artifacts/tt930_early_high')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(H.ROOT/'summary.json')['legal']==[[1,6],[0,1]]
    pins = _read(Z.PLAN)['pins']
    files = [Path(__file__),Path(Z.__file__),Path(H.__file__),Path(U.__file__),Z.PLAN,
             Z.ROOT/'summary.json',H.ROOT/'summary.json',U.PLAN,U.ROOT/'summary.json']
    pins.update(_read(U.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = _read(H.PLAN)['cases']
    assert {r['case']['id'] for r in cases}.isdisjoint(c['id'] for c in _read(U.PLAN)['cases'])
    _write(PLAN,dict(pins=pins,cases=cases,
        method='Seven high TT928 failures rescued by teacher. Retain TT910 '
        'paired field, add other-launch successful high demonstrations '
        'from +6 through +20 in the same format, each predicting the '
        'next ten drives. Initiate the optical TT767 stroke at +6 on '
        'the early TT929 energy cue with teacher data excluded by launch. '
        'Actual public camera and body updates. Replay signed prefix '
        'and independently reissue each native suffix. No same-query '
        'feedback, no threshold selection. All are known failures, '
        'not a measure of skill retention or score.',
        gate='Require >=3/7 paid across at least two launches and one '
        'save from each of the two studies. If so, test protected wins, '
        'earlier vs later control and rotated examples before extension. '
        'Otherwise stop this field insertion.'))


def lessons(m,cases):
    for r in cases:
        z = _read(Path(r['f']))
        h = z['history']
        assert z['replay']['legal'] and len(z['tape'])>=30
        d = np.stack([np.array(z['tape'][j][:5])+m.actor.gain@D.F.B.body(h[14+j]['q'],
                     h[13+j]['q'],h[14+j]['ref']) for j in range(6,30)])
        x = np.stack([v['x'] for v in h[20:35]])
        assert np.all(x[:,4]<-.85)
        yield r['case']['id'],D.Q.project(x)/D.Q.SCALE,np.stack([d[j:j+10] for j in range(15)])


def trial(m,r):
    c = r['case']
    g = _read(Path(c['origin']))
    pt = g['points'][c['point']] if r['mixed'] else g['point']
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    w = pt['windows'][c['leg']]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = B.L.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    move = U.R.G.Slow(m)
    tape = []
    start = w['t']+6
    history = []
    for t in range(start+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        if t>=w['t']-14 and t<=start:
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        if t<start:
            u = np.array(pt['actions'][t])
        else:
            if t==start:
                state = O.save(a)
                assert history==w['pre']+w['ticks'][:7]
                assert Z.aperture(dict(pre=history[:14],ticks=history[14:]))>=1.25
            j = t-w['t']
            u = move.command(j,x,q,prev,ref,(stride,lo,hi))
            if j<30:
                tape.append(u.tolist())
            else:
                assert not u.any()
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (t>=start and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    offer = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(offer['legal'],t-start+1,digest)
    return dict(tape=tape,replay=replay,release=move.release,prefix=digest_json(pt['actions'][:start]))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    base = V.motor('paired').extra
    examples = list(lessons(base,p['cases']))
    awarded,cpu,files = [],0.,[]
    for i,r in enumerate(p['cases']):
        f = ROOT/f'case-{i:02}.json.gz'
        if not f.exists():
            now = process_time()
            model,ids = U.augment(base,examples,r['case']['id'],False)
            assert r['case']['id'] not in ids
            family = C.G.Z.family if r['mixed'] else V.H.family
            with (patch.object(P,'family',family),S.C.NEAR.local.partner.enabled([]),
                  P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                result = trial(model,r)
            _write(f,dict(protocol=_hash(PLAN),case=r,ids=ids,cpu=process_time()-now,**result))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==r and digest_json(z['tape'])==z['replay']['commands']
        awarded.append(z['replay']['legal'])
        files.append(_hash(f))
        cpu += z['cpu']
        print(i,awarded[-1],round(cpu,2),flush=True)
    ok = sum(awarded)>=3 and any(awarded[:3]) and any(awarded[3:])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,awarded=awarded,cpu=cpu,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
