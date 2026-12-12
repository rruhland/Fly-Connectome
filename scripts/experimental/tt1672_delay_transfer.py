"""Can table-only shoulder phase learning help first-release height tracking?"""
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import numpy as np

from . import tt1671_early_clock as E
from .tt4_transfer_trial import _hash,_read,_write

M = E.M
S, J, B, H, D = M.S, M.J, M.B, M.H, M.D
ROOT = Path('artifacts/tt1672_delay_transfer')
PLAN = ROOT/'protocol.json'
ARMS = ('original','correction','direct')
BASE = J.D.M.lag


def delays():
    fit = E.train()
    assert fit==_read(E.PLAN)['fit']
    motion = M.T.C.A.Arm().motion
    old = BASE(motion,np.eye(5)[1],M.OMEGA)
    return dict(old=old,new=fit['delay'],delta=fit['delay']-old)


def transfer(arm,table):
    def lag(motion,axis,rate):
        assert np.isclose(rate,M.OMEGA)
        estimate = BASE(motion,axis,rate)
        if arm=='original':
            return estimate
        if arm=='correction':
            return float(np.clip(estimate+table['delta'],0,.075))
        assert arm=='direct'
        return table['new']
    return lag


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(E.PLAN)
    pins = dict(p['pins'])
    files = [Path(__file__),E.PLAN,E.ROOT/'summary.json',Path(E.__file__),Path(S.__file__),
             S.A.PLAN,Path(S.A.__file__),Path(S.A.X.U.__file__),Path(S.A.X.K.__file__),
             J.FIT,S.A.END,M.T.C.MODEL]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert _read(E.ROOT/'summary.json')['passed']
    _write(PLAN,dict(arms=ARMS, pins=pins, table=delays(), cap=32, target=S.W.RISE,
        seeds=list(range(1672121201,1672121209)), physics=asdict(M.DRIVE),
        method='First drops on the nominal table ball and contact with TT1570 '
        'sampled drive and added TT1140 gusts. Same TT1290 table history, '
        'hybrid lenses and corrected rig. No online updates or prior bounce '
        'examples. Primary comparison adds only the discrepancy between '
        'measured and TT1069 shoulder lag to predicted bounce lag. Auxiliary '
        'arm substitutes the whole measured shoulder delay. Seek all first '
        'contacts awarded, at least six of eight primary improvements and '
        '20% lower mean absolute first-rise error. No claim from auxiliary.'))


def run(slot):
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    assert asdict(M.DRIVE)==plan['physics'] and plan['table']==delays()
    with (J.G.longer_neck(), patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw), B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',dict(transfer=M.DRIVE))):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        w = D.make_world('transfer',view='hybrid')
        try:
            S.A.X.U.configure(w,venue)
            for seed in plan['seeds']:
                for arm in ARMS:
                    e = _read(M.T.C.MODEL)['restitution']
                    with patch.object(J.D.M,'lag',transfer(arm,plan['table'])):
                        z = S.drop(w,venue[3],seed,e,plan['cap'])
                    proof = D.check_drop(z['trial'],guard)
                    _write(ROOT/f'{seed}-{arm}.json.gz',
                        dict(z,proof=proof,protocol=_hash(PLAN),arm=arm))
                print(seed,flush=True)
        finally:
            w.close()


def audit(f,seed,arm,plan):
    z = _read(f)
    assert z['protocol']==_hash(PLAN) and z['arm']==arm
    assert z['state']==_read(S.A.END)['end'] and z['state']['bounce']['trials']==0
    t,proof = z['trial'],z['proof']
    assert t['view']=='hybrid' and t['seed']==seed and t['physics']==plan['physics']
    assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
    assert len(proof['verified'])==t['score']
    control = S.A.X.K.Fixed(np.array(z['limits']),S.W.CENTER,S.W.RISE)
    with patch.object(J.D.M,'lag',transfer(arm,plan['table'])):
        for v,u in zip(z['history'],t['actions'],strict=True):
            assert control.step(*[None if a is None else np.array(a) for a in v]).tolist()==u
    assert control.state()==z['state']['bounce']
    event = next((e for e in t['events'] if e['kind']=='bounce' and e['index']==1),None)
    return z,dict(source=_hash(f),delay=control.delay,rise_mm=1000*event['rise'] if event else None,
                  error_mm=1000*abs(event['rise']-plan['target']) if event else None)


def analyze():
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items()) and delays()==plan['table']
    rows = []
    for seed in plan['seeds']:
        row = dict(seed=seed)
        for arm in ARMS:
            z,r = audit(ROOT/f'{seed}-{arm}.json.gz',seed,arm,plan)
            if arm=='original':
                base = z
            assert base['trial']['events'][0]==z['trial']['events'][0]
            diff = next((i for i,(a,b) in enumerate(zip(base['trial']['actions'],z['trial']['actions']))
                         if a!=b),None)
            n = diff+1 if diff is not None else len(z['history'])
            assert base['history'][:n]==z['history'][:n]
            row[arm] = dict(r,different_tick=diff)
        rows.append(row)
    success = all(r[a]['rise_mm'] is not None for r in rows for a in ARMS)
    avg = {a:mean(r[a]['error_mm'] for r in rows) for a in ARMS} if success else {}
    wins = {a:sum(r[a]['error_mm']<r['original']['error_mm'] for r in rows)
            for a in ARMS[1:]} if success else {}
    passed = success and wins['correction']>=6 and avg['correction']<=.8*avg['original']
    return dict(protocol=_hash(PLAN),rows=rows,average_mm=avg,wins=wins,passed=passed)


def report():
    z = analyze()
    print(z['average_mm'],z['wins'],z['passed'])
    _write(ROOT/'summary.json',z)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
