"""Verify every TT934 physical return and count coverage separately from requests."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import os
import sys
from . import tt934_early_games as Y, tt817_mixed_audit as A
from .tt4_transfer_trial import _read,_write,_hash

G = Y.G
S,P = G.S,G.P
ROOT = Path('artifacts/tt935_mixed_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = G.check()
    t = G.ROOT/'summary.json'
    pins = p['pins']
    files = [Path(__file__),Path(A.__file__),Path(A.flight.__file__),Path(A.witness.__file__),G.PLAN,t]
    files += [Path(Y.__file__),Path(G.__file__),Path(__file__).with_name('tt934_report.py')]
    for role in Y.ROLES:
        report = G.ROOT/f'{role}.json'
        assert _hash(report)==_read(t)['reports'][role]
        files.append(report)
        for i,h in zip(G.INDICES,_read(report)['files'],strict=True):
            f = G.path(role,i)
            assert _hash(f)==h
            files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,method='Independent command and native '
        'CAD reissue of every TT934 point, by condition. Measure precontact '
        'commitments, actual depth-resolved atlas patches and verified '
        'high crossings across all earned responses. Retain missing '
        'contacts and failures. Patches describe potential poses and '
        'incident directions, not a guarantee of dynamic reachability.'))


def path(role,i,j):
    return ROOT/f'{role}-{i:02}-{j:02}.json.gz'


def run(role,slot):
    assert role in Y.ROLES
    plan = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in plan['pins'].items())
    os.sched_setaffinity(0,{slot})
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    rows,files,proofs = [],{},[]
    with (S.C.speed.fast_court(),A.witness.court(ready) as (court,cad),
          S.C.NEAR.local.partner.enabled([]),P.broadened(court),
          patch.object(S.M.C.core,'draw',P.draw)):
        court.max_steps = 1000000
        for i in G.INDICES:
            src = G.path(role,i)
            g = _read(src)
            G.check_families(g)
            count = 0
            for j,pt in enumerate(g['points']):
                f = path(role,i,j)
                if not f.exists():
                    result = A.replay(court,cad,pt)
                    _write(f,dict(protocol=_hash(PLAN),source=_hash(src),**result))
                r = _read(f)
                assert r['protocol']==_hash(PLAN) and r['source']==_hash(src)
                files[str(f)] = _hash(f)
                count = A.witness.validate_record(r['native'],pt,count)['closing']
                proofs.append(r['native'])
                for q in r['receipts']:
                    leg = q['leg']
                    assert pt['credit'][leg]['legal']==q['legal']
                    req = P.family(pt['card'],leg)
                    e = pt['credit'][leg]['eligibility'] or {}
                    rows.append(dict(i=i,j=j,leg=leg,early=bool(e.get('early')),request=req,choice=q['choice'],legal=q['legal'],
                        high=q['high_patch'] is not None,touch=q['contact'] is not None,
                        cells=q['independent_cells']))
            assert count==g['returns']
            print(i,count,len(rows),flush=True)
    paid = sum(r['stats']['near'] for r in proofs)
    earned = [r for r in rows if r['leg']]
    replied = sum(r['stats']['answered'] for r in proofs)
    assert paid==sum(r['legal'] for r in rows) and len(earned)==replied
    stats = {}
    for req in P.FAMILIES:
        group = [r for r in earned if r['request']==req]
        stats[req] = dict(n=len(group),paid=sum(r['legal'] for r in group),
            fallback=sum(r['choice']=='core' for r in group),high=sum(r['high'] for r in group),
            supported=sum(bool(r['cells']) for r in group),no_contact=sum(not r['touch'] for r in group))
    result = dict(paid=paid,replies=replied,by_request=stats,
        high=sum(r['high'] for r in earned),high_paid=sum(r['high'] and r['legal'] for r in earned),
        early=sum(r['early'] for r in rows),early_paid=sum(r['early'] and r['legal'] for r in rows),
        high_early=sum(r['early'] and r['high'] for r in rows),
        samples=sum(r['clearance']['native_steps_and_final'] for r in proofs),
        nearest=min(r['clearance']['nearest']['signed_m'] for r in proofs),
        cpu=sum(r['court_reissue_cpu_s'] for r in proofs),
        distinct=len({tuple(c) for r in earned for c in r['cells']}))
    print(result)
    _write(ROOT/f'{role}.json',dict(protocol=_hash(PLAN),rows=rows,files=files,stats=result))


if __name__=='__main__':
    with Y.context():
        design() if sys.argv[1]=='design' else run(sys.argv[1],int(sys.argv[2]))
