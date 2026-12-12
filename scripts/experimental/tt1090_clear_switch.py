"""Prospective replication with the extra physical blade clearance."""
from pathlib import Path
from dataclasses import asdict
import sys
import numpy as np
from . import tt1064_clear_grasp as G,tt1071_unseen_switch as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1090_clear_switch')
PLAN = ROOT/'protocol.json'
W,P,M,V = C.W,C.P,C.M,C.V


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(C.PLAN)['pins']
    pins.update(_read(G.PLAN)['pins'])
    files = [Path(__file__),C.PLAN,C.ROOT/'summary.json',G.PLAN,G.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seeds=P.CONFIRM_SEEDS[1:4],
        views=['wrist','hybrid'],caps=[2400,420,420],
        method='Verify the unchanged TT1069 movement under TT1064 physical '
        'spacing. Repeat in two settings now familiar to investigators. '
        'Use three previously unplayed matched drops per profile per view. '
        'Start each drop from the same table tennis memory, no bounce '
        'examples or feedback from preceding drops. Allow online updates '
        'within each trial. Stop a long first test at 40 seconds and two '
        'more releases each at seven seconds. Measure first seven seconds '
        'uniformly for survival. Report all trials, independent verification '
        'of paid flights, joint clearance, upper limit on trial duration.',
        gate='Seek survival at seven seconds on >=5/6 trials per view and '
        'at least one clear long trial with >=100 bounces per view. '
        'Never count a censored trial as a drop. Do not infer hardware '
        'reliability. Stop a view after two actual losses below five '
        'bounces in its first profile and report if triggered.'))
    print(_hash(PLAN))


def path(profile,view,i):
    return ROOT/f'{profile}-{view}-{i}.json.gz'


def run(view):
    p = _read(PLAN)
    assert view in p['views']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with G.longer_neck():
        guard = G.audit.audit_cad()
    for profile in p['profiles']:
        with G.longer_neck():
            w = V.WristWorld(view=view,physics=asdict(P.PROFILES[profile]))
        low = 0
        try:
            for i,(seed,cap) in enumerate(zip(p['seeds'],p['caps'],strict=True)):
                f = path(profile,view,i)
                if not f.exists():
                    m = M.Oscillator(w.limits,W.CENTER,W.RISE)
                    z = C.C.B.play(w,m,seed,cap)
                    z.update(profile=profile,view=view,protocol=_hash(PLAN))
                    _write(f,z)
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['trial']['seed']==seed
                t = z['trial']
                print(profile,view,i,t['score'],t['ticks'],t['reason'],flush=True)
                receipt = ROOT/f'audit-{profile}-{view}-{i}.json.gz'
                if not receipt.exists():
                    with G.longer_neck():
                        proof = G.audit.replay(f,guard,rgb=False)
                    assert proof['blade_gripper_m']>0
                    _write(receipt,proof)
                assert _read(receipt)['digest']==_hash(f)
                low += t['score']<5 and not z['censored']
                if profile==p['profiles'][0] and low>=2:
                    return
        finally:
            w.close()


def report():
    p = _read(PLAN)
    rows = []
    for view in p['views']:
        low = 0
        for profile in p['profiles']:
            for i in range(3):
                if low>=2:
                    break
                f = path(profile,view,i)
                z = _read(f)
                r = z['trial']
                assert z['protocol']==_hash(PLAN) and r['seed']==p['seeds'][i]
                receipt = ROOT/f'audit-{profile}-{view}-{i}.json.gz'
                a = _read(receipt)
                assert a['digest']==_hash(f) and a['blade_gripper_m']>0
                assert r['score']==len(a['verified'])
                rows.append(dict(view=view,profile=profile,i=i,file=_hash(f),audit=_hash(receipt),
                    score=r['score'],survived=r['ticks']>420 or z['censored'],capped=z['censored'],
                    seconds=r['time'],gap=a['blade_gripper_m'],other=a['nearest'][2]))
                if profile==p['profiles'][0] and r['score']<5 and not z['censored']:
                    low += 1
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))
    print([(r['view'],r['profile'],r['i'],r['score'],r['capped']) for r in rows])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
