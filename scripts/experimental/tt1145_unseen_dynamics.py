"""Test a table-tennis checkpoint on novel actuator and air dynamics."""
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1140_drive_air as D, tt1125_face_transfer as S
from .tt4_transfer_trial import _read,_write,_hash

J,P,F = S.J,S.P,S.F
B,H,W = J.B,J.H,J.W
ROOT = Path('artifacts/tt1145_unseen_dynamics')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(S.PLAN)
    files = [Path(__file__),Path(D.__file__),S.PLAN,Path(S.__file__),
             Path('artifacts/tt1141_neutral_drive/summary.json')]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],profiles=list(D.PROFILES),views=S.VIEWS,
        seeds={k:v[:2] for k,v in D.SEEDS.items()},cap=420,
        method='First player trials on TT1140. TT1114 unmodified, 134 degree '
        'common mount and eight table tennis camera prefixes. Same '
        'physical lenses in both tasks. First release under each profile '
        'and camera mode from table tennis alone, with online learning. '
        'Carry response into one second release on that profile. No '
        'response sharing across profiles or modes. Only images, encoder, '
        'reference and user goal at play. Profile known to the evaluator. '
        'Verify command regeneration, force trace, contacts and clearance.',
        gate='Report all eight. Look for at least ten bounces on each first '
        'release and at least six of eight runs still active at 420. '
        'This screen cannot establish repeatability or superiority over '
        'frozen. No further trial on these seeds counts as first exposure.'))


def configure(w,venue):
    source,_,_,rig,*_ = venue
    w.arena.model.camera(B.WRIST_CAMERA).fovy[0] = B.FOV
    if w.view=='hybrid':
        key = B.CAMERAS['left'][0]
        for name in ('pos','quat','fovy'):
            getattr(w.arena.model.camera(key),name)[:] = getattr(source.model.camera(key),name)
        w._lenses = {'left':rig.fixed['left']}
    w._wrist = H.Calibrated(H.initial(rig.wrist),J.E.Registration(_read(J.FIT)))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        for view in p['views']:
            for profile in p['profiles']:
                w = D.make_world(profile,view=view)
                try:
                    configure(w,venue)
                    m = F.Face(w.limits,W.CENTER,W.RISE)
                    for i,seed in enumerate(p['seeds'][profile]):
                        f = ROOT/f'{view}-{profile}-{i}.json.gz'
                        before = m.state()
                        if not f.exists():
                            z = J.L.C.C.B.play(w,m,seed,p['cap'])
                            _write(f,dict(z,protocol=_hash(PLAN),fit=_hash(J.FIT)))
                        z = _read(f)
                        t = z['trial']
                        assert t['seed']==seed and t['view']==view and z['before']==before
                        assert t['physics']==asdict(D.PROFILES[profile])
                        assert z['protocol']==_hash(PLAN) and z['fit']==_hash(J.FIT)
                        J.D.restore(m,z['after'])
                        J.D.inspect(z,w.limits,F.Face)
                        proof = ROOT/('audit-'+f.name)
                        if not proof.exists():
                            a = D.check_drop(t,guard)
                            _write(proof,dict(a,source=_hash(f)))
                        assert _read(proof)['source']==_hash(f)
                        print(view,profile,i,t['score'],t['ticks'],t['reason'],flush=True)
                finally:
                    w.close()


def report():
    p = _read(PLAN)
    rows = []
    for view in p['views']:
        for profile in p['profiles']:
            prev = None
            for i,seed in enumerate(p['seeds'][profile]):
                f = ROOT/f'{view}-{profile}-{i}.json.gz'
                z = _read(f)
                t = z['trial']
                proof = ROOT/('audit-'+f.name)
                a = _read(proof)
                assert t['seed']==seed and t['physics']==asdict(D.PROFILES[profile])
                assert a['source']==_hash(f) and len(a['verified'])==t['score']
                assert a['trace']==t['motor']['goals_and_force_sha256']
                assert z['before']==prev if i else z['before']['trials']==0
                prev = z['after']
                rows.append(dict(profile=profile,view=view,i=i,source=_hash(f),audit=_hash(proof),
                    score=t['score'],ticks=t['ticks'],gap=a['gap'],survived=z['censored'],
                    updates=prev['trials']-z['before']['trials']))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
