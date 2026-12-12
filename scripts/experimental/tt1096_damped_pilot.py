"""Paired wrist trial on the two failed historical TT1070 third releases."""
from pathlib import Path
import sys
from . import tt1095_depth_feedback as T, tt1064_clear_grasp as G
from .tt4_transfer_trial import _read,_write,_hash

B,W = T.B,T.W
ROOT = Path('artifacts/tt1096_damped_pilot')
PLAN = ROOT/'protocol.json'
ROLES = {'base':T.M.Oscillator,'damped':T.Damped}


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    cases = []
    for profile in ('native','loaded'):
        f = B.ROOT/f'{profile}-wrist-2.json.gz'
        z = _read(f)
        assert not z['censored']
        cases.append(dict(profile=profile,origin=str(f),seed=z['trial']['seed']))
    files = [Path(__file__),Path(T.__file__),Path(G.__file__),Path(G.audit.__file__),G.PLAN,
             B.PLAN,T.M.T.A.MODEL,T.M.T.C.MODEL,*(Path(c['origin']) for c in cases)]
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cap=180,roles=list(ROLES),
        method='Third wrist release on each of the two failed TT1070 development profiles. '
        'TT1064 spaced blade in both arms. First matched test uses table tennis only '
        'before the release. An additional matched diagnostic restores the original '
        'online state before the failure to isolate the depth correction. No fit or '
        'selection from prior bounce examples. Keep all updates during the trial. '
        'No confirmation releases or other unmatched seeds.',
        gate='For TT1090 replication require both new table-tennis-only starts to survive '
        'the three-second screen with at least five bounces, and neither paired restoration '
        'to lose a baseline survival. Report cancellations and failed responses separately.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    rows = []
    for c in p['cases']:
        profile = c['profile']
        with G.longer_neck():
            w = B.V.WristWorld(view='wrist',physics=B.P.PROFILES[profile])
        try:
            for source in ('tt','prior'):
                for role,cls in ROLES.items():
                    f = ROOT/f'{profile}-{source}-{role}.json.gz'
                    if not f.exists():
                        m = cls(w.limits,W.CENTER,W.RISE)
                        if source=='prior':
                            T.restore(m,_read(Path(c['origin']))['before'])
                        z = B.B.play(w,m,c['seed'],p['cap'])
                        z.update(protocol=_hash(PLAN),role=role,source=source,profile=profile,view='wrist')
                        _write(f,z)
                    z = _read(f)
                    assert z['protocol']==_hash(PLAN) and z['trial']['seed']==c['seed']
                    note = T.inspect(z,w.limits,cls)
                    r = dict(profile=profile,source=source,role=role,file=f.name,digest=_hash(f),
                             score=z['trial']['score'],capped=z['censored'],**note)
                    rows.append(r)
                    print(profile,source,role,r['score'],r['capped'],r['ticks'],flush=True)
        finally:
            w.close()
    pairs = list(zip(rows[::2],rows[1::2],strict=True))
    for u,v in pairs:
        assert _read(ROOT/u['file'])['before']==_read(ROOT/v['file'])['before']
    ok = all((v['capped'] and v['score']>=5) if v['source']=='tt'
             else (v['capped'] or not u['capped']) for u,v in pairs)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,advance=ok))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
