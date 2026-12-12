"""Does extra table tennis stereo experience improve wrist-only skill transfer?"""
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch
import sys
import numpy as np
from . import tt1059_shared_calibration as H,tt1058_mount_audit as audit
from . import tt1091_simultaneous_contact as contact,tt1095_depth_feedback as D
from . import tt1090_clear_switch as L
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1110_common_body')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'long.json'
SHORT = H.ROOT/'calibration.json'
G,V,P,W = L.G,L.V,L.P,L.W
B,E = H.both,H.E
ROLES = ('long','short','nominal')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    pins = _read(L.PLAN)['pins']
    for name,h in p['pins'].items():
        pins[str(Path(name).resolve().relative_to(Path.cwd()))] = h
    files = [Path(m.__file__) for m in (H,audit,contact,D,B,H.B,E)]
    files += [Path(__file__),H.PLAN,H.ROOT/'summary.json',SHORT,*[H.C.game(i) for i in range(8)]]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seeds=P.CONFIRM_SEEDS[11:13],
        roles=ROLES,cap=420,practice=list(range(8)),
        method='Same TT1059 physical camera board, aperture, intrinsics, '
        'longer paddle neck and body in both skills. Estimate camera orientation '
        'from only the first two or first eight table tennis practice prefixes. '
        'Nominal uses neither. Freeze calibration and supply only the wrist '
        'images at 60 Hz during bouncing, no external eye. Use the same '
        'TT1095 direct movement in all roles. No bounce practice weights. '
        'Initialize separately on two new matched releases in two changed '
        'physics settings. Only public observations and the objective '
        'enter the learner. Do not choose a correction after testing.',
        gate='Seek >=3 of 4 survivals in long and >=2 extra over nominal. '
        'Credit six more practice sequences if two more survivals than '
        'short or >25% improvement in total and ratio to short angular '
        'error <.75. Otherwise keep short calibration for study.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def fit():
    p = check()
    with G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),B.env(0) as (venue,hardware):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        nominal = H.initial(venue[3].wrist)
        m = H.practice(venue,nominal,p['practice'])
        _write(FIT,m.checkpoint())
        print(m.count,_hash(FIT))


def run(profile):
    p = check()
    assert profile in p['profiles']
    with G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),B.board.builder(B.SPEC):
        guard = audit.drops.audit_cad()
        w = V.WristWorld(view='wrist',physics=asdict(P.PROFILES[profile]))
        try:
            w.arena.model.camera(B.WRIST_CAMERA).fovy[0] = B.FOV
            rig = E.Rig.from_arena(w.arena)
            nominal = H.initial(rig.wrist)
            for role in ROLES:
                fit = E.Registration(None if role=='nominal' else _read(FIT if role=='long' else SHORT))
                w._wrist = H.Calibrated(nominal,fit)
                before = fit.checkpoint()
                for i,seed in enumerate(p['seeds']):
                    path = ROOT/f'{profile}-{role}-{i}.json.gz'
                    if not path.exists():
                        m = D.Damped(w.limits,W.CENTER,W.RISE)
                        z = L.C.C.B.play(w,m,seed,p['cap'])
                        assert fit.checkpoint()==before
                        _write(path,dict(z,protocol=_hash(PLAN),profile=profile,role=role,
                                         fit=_hash(FIT)))
                    z = _read(path)
                    print(profile,role,i,z['trial']['score'],z['trial']['ticks'],flush=True)
                    f = ROOT/('audit-'+path.name)
                    if not f.exists():
                        with patch.object(audit.drops,'Audit',contact.Simultaneous):
                            proof = audit.check_drop(z['trial'],guard)
                        _write(f,dict(proof,source=_hash(path)))
        finally:
            w.close()


def report():
    p = check()
    rows = []
    for profile in p['profiles']:
        for role in ROLES:
            for i,seed in enumerate(p['seeds']):
                f = ROOT/f'{profile}-{role}-{i}.json.gz'
                z = _read(f)
                tape = z['trial']
                proof = ROOT/('audit-'+f.name)
                a = _read(proof)
                assert z['protocol']==_hash(PLAN) and z['fit']==_hash(FIT)
                assert a['source']==_hash(f) and len(a['verified'])==tape['score'] and tape['seed']==seed
                rows.append(dict(profile=profile,i=i,role=role,digest=_hash(f),proof=_hash(proof),
                       visible=sum(x is not None for x,*_ in z['history']),n=tape['ticks'],
                       score=tape['score'],censored=z['censored'],gap=a['gap']))
    with G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),B.env(0) as (venue,_):
        rig = venue[3]
        nominal = H.initial(rig.wrist)
        errors = [H.C.grade_error(E.Registration(_read(f)),rig,nominal,venue[0].joints.copy())
                  for f in (FIT,SHORT)]
    print(errors,[(r['profile'],r['role'],r['score'],r['censored']) for r in rows])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=_hash(FIT),degrees=errors,rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
