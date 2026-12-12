"""Matched historical wrist drops with no bounce memory at entry to each trial."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1096_damped_pilot as S, tt1091_simultaneous_contact as Check
from .tt4_transfer_trial import _read,_write,_hash

C,T,G,B = Check.C,S.T,S.G,S.B
ROOT = Path('artifacts/tt1097_depth_transfer')
PLAN = ROOT/'protocol.json'
CAP = 420


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(S.ROOT/'summary.json')['advance']
    files = [Path(__file__),Path(T.__file__),Path(S.__file__),Path(C.__file__),Path(Check.__file__),
             Path(G.__file__),Path(G.audit.__file__),C.PLAN,S.PLAN,S.ROOT/'summary.json',
             T.PLAN,T.ROOT/'summary.json',Path(T.M.__file__),T.M.T.A.MODEL,T.M.T.C.MODEL]
    cases = []
    p = _read(C.PLAN)
    for profile in p['profiles']:
        for i,seed in enumerate(p['seeds']):
            f = C.path(profile,'wrist',i)
            a = f.with_name('audit-'+f.name)
            z = _read(f)
            assert z['protocol']==_hash(C.PLAN) and z['trial']['seed']==seed
            assert _read(a)['digest']==_hash(f)
            files.extend([f,a])
            cases.append(dict(origin=str(f),audit=str(a),seed=seed,profile=profile,index=i))
    assert len(cases)==6
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cap=CAP,method='All six previously played TT1090 wrist drops with the same TT1064 '
        'blade clearance and unchanged physical settings. Table tennis only initial '
        'memory for each trial. Use TT1095 as fixed before TT1096 and keep online '
        'updates. Compare with the corresponding historical original through exactly '
        'seven seconds or earlier failure. Check every command against its observed '
        'inputs and independently verify flights and clearance by native reissue. '
        'Count all missing frames after the unavailable first velocity estimate. '
        'The outcomes of earlier trials could be seen during development. No new '
        'confirmation seeds, dedicated training or claim of qualification.',
        gate='Encouraging if at least five of six survive to seven seconds, at least '
        'one more than baseline, and no matched baseline survival is lost. Report '
        'all scores, counts of missing estimates and saturated commands.'))


def measure(z,receipt,limits,cls):
    t = z['trial']
    assert t['score']==len(receipt['verified']) and receipt['blade_gripper_m']>0
    check = T.inspect(z,limits,cls)
    return dict(score=sum(a<=7.+1e-9 for _,a in receipt['verified']),
                survived=t['ticks']>CAP or z['censored'],ticks=min(CAP,t['ticks']),
                missing=sum(i<CAP for i in check['missing']),saturated=sum(i<CAP for i in check['saturated']),
                gap=receipt['blade_gripper_m'],other=receipt['nearest'][2])


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    with G.longer_neck():
        guard = G.audit.audit_cad()
    rows = []
    for c in p['cases']:
        origin = Path(c['origin'])
        old = _read(origin)
        profile = c['profile']
        f = ROOT/origin.name
        with G.longer_neck():
            w = B.V.WristWorld(view='wrist',physics=B.P.PROFILES[profile])
        try:
            limits = w.limits
            m = T.Damped(limits,T.W.CENTER,T.W.RISE)
            assert m.state()==old['before']
            if not f.exists():
                z = B.B.play(w,m,c['seed'],CAP)
                z.update(protocol=_hash(PLAN),profile=profile,view='wrist')
                _write(f,z)
            z = _read(f)
            assert z['before']==old['before'] and z['protocol']==_hash(PLAN)
            for k in ['seed','physics','view']:
                assert z['trial'][k]==old['trial'][k]
            assert z['history'][0]==old['history'][0]
            print(profile,c['index'],z['trial']['score'],z['trial']['ticks'],z['trial']['reason'],flush=True)
        finally:
            w.close()
        receipt = ROOT/('audit-'+f.name)
        if not receipt.exists():
            with G.longer_neck(),patch.object(G.audit,'Audit',Check.Simultaneous):
                _write(receipt,G.audit.replay(f,guard,rgb=False))
        proof = _read(receipt)
        assert proof['digest']==_hash(f)
        r = dict(profile=profile,index=c['index'],trial=_hash(f),audit=_hash(receipt),
                 base=measure(old,_read(Path(c['audit'])),limits,T.M.Oscillator),
                 damped=measure(z,proof,limits,T.Damped))
        print(r['base'],r['damped'],flush=True)
        rows.append(r)
    scores = {k:sum(r[k]['survived'] for r in rows) for k in ['base','damped']}
    spoiled = sum(r['base']['survived'] and not r['damped']['survived'] for r in rows)
    ok = scores['damped']>=5 and scores['damped']>scores['base'] and not spoiled
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,survival=scores,spoiled=spoiled,advance=ok))
    print(scores,spoiled,ok)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
