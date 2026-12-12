"""Repeat two TT1750 policies using wrist RGB alone on the same first releases."""
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import numpy as np

from . import tt1750_changed_contact as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1754_wrist_recheck')
PLAN = ROOT/'protocol.json'
ARMS = ('original','span_free')
J,B,H,D,T = P.J,P.B,P.H,P.D,P.T
A = P.S.A


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = P.check()
    files = [P.PLAN,P.ROOT/'summary.json',Path(P.__file__),Path(__file__),
             Path(A.sensor.shared.__file__),Path(A.__file__)]
    for seed in p['seeds']:
        files.extend(P.ROOT/f'{seed}-{arm}.json.gz' for arm in ARMS)
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,arms=ARMS,cap=32,seeds=p['seeds'],profiles=p['profiles'],
        method='After TT1750 results, repeat original and spanning with '
        'wider speed range on the identical releases, poses and physics '
        'with only wrist RGB available during the drop. Both retain prior '
        'two-camera table experience, including registration. No refit. '
        'Compare first rises against each other and paired hybrid results. '
        'Look for six of eight improvements and 20% lower mean error. '
        'Historical lens ablation only.'))


def check():
    p = _read(PLAN)
    original = P.check()
    assert p['seeds']==original['seeds'] and p['profiles']==original['profiles']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def run(slot):
    p = check()
    priors = T.priors()
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw), B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',P.PROFILES)):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        for key in P.PROFILES:
            w = D.make_world(key,view='wrist')
            try:
                A.X.U.configure(w,venue)
                for seed,k in zip(p['seeds'],p['profiles'],strict=True):
                    if key!=k:
                        continue
                    for arm in ARMS:
                        kind,lower = P.ARMS[arm]
                        with patch.object(T.K,'Fixed',T.Measured):
                            m = A.player(w,venue[3],'wrist',_read(A.END)['end'],'frozen')
                        m.bounce.e,m.bounce.lower = priors[kind],lower
                        before = m.checkpoint()
                        packets = []
                        step = m.bounce.step

                        def record(x,q,ref):
                            packets.append([None if x is None else x.tolist(),q.tolist(),ref.tolist()])
                            return step(x,q,ref)

                        with patch.object(m.bounce,'step',record):
                            tape,rgb = A.drop(w,m,seed,p['cap'])
                        assert m.checkpoint()==before
                        proof = D.check_drop(tape,guard)
                        _write(ROOT/f'{seed}-{arm}.json.gz',dict(protocol=_hash(PLAN),state=before,
                              arm=arm,trial=tape,rgb=rgb,proof=proof,history=packets))
                    print(key,seed,flush=True)
            finally:
                w.close()


def analyze():
    p = check()
    table = _read(P.ROOT/'summary.json')['rows']
    rows = []
    for i,(seed,key) in enumerate(zip(p['seeds'],p['profiles'],strict=True)):
        row = dict(seed=seed,profile=key)
        for arm in ARMS:
            other = P.ROOT/f'{seed}-{arm}.json.gz'
            assert _hash(other)==table[i][arm]['source']
            hybrid = _read(other)
            f = ROOT/f'{seed}-{arm}.json.gz'
            z = _read(f)
            t,proof = z['trial'],z['proof']
            assert z['protocol']==_hash(PLAN) and z['state']==hybrid['state'] and z['arm']==arm
            assert t['view']=='wrist' and t['physics']==hybrid['trial']['physics'] and t['seed']==seed
            assert t['events'][0]==hybrid['trial']['events'][0]
            assert proof['trace']==t['motor']['goals_and_force_sha256'] and proof['gap']>0
            assert len(proof['verified'])==t['score']
            m = T.Measured(np.array(hybrid['limits']),P.S.W.CENTER,P.S.W.RISE)
            m.e,m.lower = z['state']['bounce']['e'],P.ARMS[arm][1]
            for packet,u in zip(z['history'],t['actions'],strict=True):
                assert m.step(*[None if x is None else np.array(x) for x in packet]).tolist()==u
            assert m.state()==z['state']['bounce']
            first = next((e for e in t['events'] if e['kind']=='bounce' and e['index']==1),None)
            row[arm] = dict(source=_hash(f),rise_mm=first['rise']*1000 if first else None,
                error_mm=1000*abs(first['rise']-P.S.W.RISE) if first else None,
                hybrid_mm=table[i][arm]['error_mm'])
        rows.append(row)
    complete = all(r[k]['error_mm'] is not None for r in rows for k in ARMS)
    avg = {k:mean(r[k]['error_mm'] for r in rows) for k in ARMS} if complete else {}
    wins = sum(r['span_free']['error_mm']<r['original']['error_mm'] for r in rows) if complete else 0
    return dict(protocol=_hash(PLAN),rows=rows,mean_mm=avg,wins=wins,
                passed=complete and wins>=6 and avg['span_free']<=.8*avg['original'])


def report():
    result = analyze()
    print(result['mean_mm'],result['wins'],result['passed'])
    _write(ROOT/'summary.json',result)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
