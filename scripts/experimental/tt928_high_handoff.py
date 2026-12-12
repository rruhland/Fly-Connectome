"""Localize the part of a high teacher stroke needed before the last decision."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt923_high_reuse as B,tt914_early_recovery as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

C,S,P,O,D = B.C,B.S,B.P,B.L.O,B.D
ROOT = Path('artifacts/tt928_high_handoff')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins,files,cases = {},[Path(__file__),Path(O.__file__),Path(B.D.F.B.__file__),B.PLAN,B.ROOT/'summary.json'],[]
    for m in [R,C]:
        pins.update(_read(m.PLAN)['pins'])
        files += [m.PLAN,m.ROOT/'summary.json']
        for i,h in enumerate(_read(m.ROOT/'summary.json')['files']):
            f = m.path(i)
            assert _hash(f)==h
            z = _read(f)
            if z['replay']['legal'] and z['case'].get('high',True):
                files.extend([f,Path(z['case']['origin'])])
                cases.append(dict(f=str(f),case=z['case'],mixed=m is C))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert len(cases)==7
    _write(PLAN,dict(pins=pins,cases=cases,
        method='All seven high recoveries with onset coaching in TT914 '
        'and TT922. Reissue original prefix and exact teacher tape. '
        'Then retain the learner up to +6 or +10 and give the exact '
        'successful teacher movement from that time forward as either '
        'joint commands or absolute feedback drives with live TT653 gain. '
        'Replay each native branch independently through the award. '
        'Diagnostic same-ball oracle only. Training labels and future '
        'commands are unavailable to the deployed motor.',
        gate='If >=5/7 remain legal with feedback at +10, focus on '
        'retrieving the finish. If >=5/7 at +6 only, test early skill '
        'acquisition. Otherwise investigate preparation before the cue. '
        'Report both feedback and open-loop results.'))


def trial(m,r):
    z = _read(Path(r['f']))
    c = r['case']
    g = _read(Path(c['origin']))
    pt = g['points'][c['point']] if r['mixed'] else g['point']
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    w = pt['windows'][c['leg']]
    assert w['t']==z['onset'] and z['prefix']==digest_json(pt['actions'][:w['t']])
    assert not pt['credit'][c['leg']]['legal']
    for u in pt['actions'][:w['t']]:
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
    initial = O.save(a)
    teacher = O.branch(c,initial,np.array(z['tape']))
    assert teacher==z['replay']
    history = z['history']
    drives = [np.array(u[:5])+m.actor.gain@D.F.B.body(v['q'],history[13+j]['q'],v['ref'])
              for j,(u,v) in enumerate(zip(z['tape'],history[14:]))]
    assert len(drives)==len(z['tape'])
    rows = []
    for tick in (6,10):
        O.load(a,initial)
        ref = np.array(w['ticks'][0]['ref'])
        for u in pt['actions'][w['t']:w['t']+tick]:
            prev = a.joints.copy()
            end,cap,_ = O.advance(a,u)
            assert not cap and not end
            ref = np.clip(ref+stride*u,lo,hi)
        assert np.array_equal(a.joints,w['ticks'][tick]['q']) and np.array_equal(ref,w['ticks'][tick]['ref'])
        state = O.save(a)
        plain = O.branch(c,state,np.array(z['tape'][tick:]))
        O.load(a,state)
        tape = []
        for drive in drives[tick:]:
            q = a.joints.copy()
            u = m.actor.act('optical',drive,q,prev,ref,(stride,lo,hi))
            tape.append(u.tolist())
            end,cap,_ = O.advance(a,u)
            assert not cap and not end
            prev,ref = q,np.clip(ref+stride*u,lo,hi)
        result = O.branch(c,state,np.array(tape))
        check = O.branch(c,initial,np.array(pt['actions'][w['t']:w['t']+tick]+tape))
        assert result['events']==check['events'] and result['legal']==check['legal']
        rows.append(dict(tick=tick,plain=plain,feedback=result,tape=tape))
    return rows


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([4])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = B.V.motor('paired')
    files,records,cpu = [],[],0.
    for i,r in enumerate(p['cases']):
        f = ROOT/f'case-{i:02}.json.gz'
        if not f.exists():
            t = process_time()
            family = C.G.Z.family if r['mixed'] else B.V.H.family
            with (patch.object(P,'family',family),S.C.NEAR.local.partner.enabled([]),
                  P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                rows = trial(m,r)
            _write(f,dict(rows=rows,protocol=_hash(PLAN),case=r,cpu=process_time()-t))
        q = _read(f)
        assert q['protocol']==_hash(PLAN) and q['case']==r
        files.append(_hash(f))
        cpu += q['cpu']
        records.append([[v[k]['legal'] for k in ('plain','feedback')] for v in q['rows']])
        print(i,records[-1],round(cpu,1),flush=True)
    s = np.sum(records,axis=0).tolist()
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,grades=records,cpu=cpu,legal=s))


if __name__=='__main__':
    globals()[sys.argv[1]]()
