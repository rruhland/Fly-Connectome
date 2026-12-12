"""Hold the table camera and gripper fixed while switching tasks and physics."""
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict
import sys
from . import tt1110_common_body as J, tt1111_optical_reuse as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1113_common_pair')
PLAN = ROOT/'protocol.json'
B,H,V,W = J.B,J.H,J.V,J.W


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(R.PLAN)
    files = [Path(__file__),R.PLAN,R.ROOT/'summary.json',Path(R.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Same TT1111 drops, same calibration and player. Restore '
        'the external camera with the lens and transform it had in table '
        'tennis. Simultaneous wrist and left detections reconstruct position. '
        'Previous table tennis images are the only calibration source. '
        'No update to static camera assumptions within the drop. Measure '
        'physical survival over seven seconds on matched historical releases '
        'with both optical memories. Native signed reissue and gap checks.',
        gate='Require >=6/8 survival with the longer fit, two more survivors '
        'than the shorter calibration and two more than the corresponding '
        'TT1111 wrist trials to advance. Stop a profile if both first '
        'long trials drop before their fifth earned bounce.')
    _write(PLAN,p)


def run(profile,slot):
    p = _read(PLAN)
    assert profile in p['profiles'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        source,_,_,rig,*_ = venue
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        w = V.WristWorld(view='hybrid',physics=asdict(J.P.PROFILES[profile]))
        try:
            w.arena.model.camera(B.WRIST_CAMERA).fovy[0] = B.FOV
            key = B.CAMERAS['left'][0]
            for name in ('pos','quat','fovy'):
                getattr(w.arena.model.camera(key),name)[:] = getattr(source.model.camera(key),name)
            w._lenses = {'left':rig.fixed['left']}
            low = 0
            for role in p['roles']:
                fit = J.E.Registration(_read(J.FIT if role=='long' else J.SHORT))
                w._wrist = H.Calibrated(H.initial(rig.wrist),fit)
                for i,seed in enumerate(p['seeds']):
                    f = ROOT/f'{profile}-{role}-{i}.json.gz'
                    if not f.exists():
                        m = J.D.Damped(w.limits,W.CENTER,W.RISE)
                        z = J.L.C.C.B.play(w,m,seed,p['cap'])
                        _write(f,dict(z,protocol=_hash(PLAN),profile=profile,role=role))
                    z = _read(f)
                    assert z['protocol']==_hash(PLAN)
                    t = z['trial']
                    print(profile,role,i,t['score'],t['ticks'],flush=True)
                    proof = ROOT/('audit-'+f.name)
                    if not proof.exists():
                        with patch.object(J.audit.drops,'Audit',J.contact.Simultaneous):
                            record = J.audit.check_drop(t,guard)
                        _write(proof,dict(record,source=_hash(f)))
                    if role=='long' and i<2 and t['score']<5 and not z['censored']:
                        low += 1
                        if low==2:
                            return
        finally:
            w.close()


def report():
    p = _read(PLAN)
    rows = []
    for profile in p['profiles']:
        low = 0
        for role in p['roles']:
            for i,seed in enumerate(p['seeds']):
                if low==2:
                    break
                f = ROOT/f'{profile}-{role}-{i}.json.gz'
                z = _read(f)
                r = z['trial']
                a = _read(ROOT/('audit-'+f.name))
                assert z['protocol']==_hash(PLAN) and a['source']==_hash(f)
                assert r['seed']==seed and len(a['verified'])==r['score']
                if role=='long' and i<2 and r['score']<5 and not z['censored']:
                    low += 1
                rows.append(dict(profile=profile,i=i,role=role,digest=_hash(f),
                    visible=sum(x is not None for x,*_ in z['history']),ticks=r['ticks'],
                    score=r['score'],censored=z['censored'],gap=a['gap']))
    print([(r['profile'],r['role'],r['score'],r['censored']) for r in rows])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
