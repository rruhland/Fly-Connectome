"""Reconcile the TT1297 apex check and test the revised criterion on new drops."""
from pathlib import Path
import sys
from unittest.mock import patch
from statistics import mean
from . import tt1297_height_pairs as P
from .tt4_transfer_trial import _hash, _read, _write

A = P.A
ROOT = Path('artifacts/tt1298_apex_check')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(P.PLAN)
    files = [Path(__file__), P.PLAN, *(P.ROOT.glob('*/wrist.json'))]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seeds=list(range(1298121201,1298121205)),
             method=p['method']+' TT1298 prospective repeat. Equality of first '
             'flight means all recorded bounce fields except gap, which measures '
             'separation from the moving paddle at apex. Require the entire '
             'release and contact events, all commands through launch and '
             'identical ball flight fields including rise. Count a mismatch '
             'as a failed panel. Report TT1297 separately with original check.')
    _write(PLAN,p)


def run(index,slot):
    with patch.multiple(P,ROOT=ROOT,PLAN=PLAN):
        P.run(index,slot)


def compare(root):
    plan = root/'protocol.json'
    p = _read(plan)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    results = []
    for i,seed in enumerate(p['seeds']):
        d = root/str(i)
        assert _read(d/'protocol.json')==dict(p,seed=seed)
        manifest = _read(d/'wrist.json')
        assert manifest['protocol']==_hash(d/'protocol.json')
        samples = []
        for arm,r in zip(p['arms'],manifest['rows'],strict=True):
            f = d/f'wrist-{arm}.json.gz'
            assert _hash(f)==r['digest'] and r['arm']==arm
            z = _read(f)
            assert z['protocol']==manifest['protocol'] and z['trial']['seed']==seed
            assert z['before']==_read(A.END)['end'] and z['trial']['physics']==p['physics']
            assert z['trial']['view']=='wrist' and z['proof']['gap']>0
            assert z['after']['table']==z['before']['table']
            if arm=='frozen':
                assert z['before']==z['after']
            samples.append(z)
        a,b = map(P.flights,samples)
        x,y = [s['trial'] for s in samples]
        n = min(15,len(a),len(b))
        diff = next((j for j,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None)
        fields = sorted(k for k in a[0].keys()|b[0].keys() if a[0].get(k)!=b[0].get(k)) if n else None
        start = (n>0 and x['events'][:2]==y['events'][:2] and
                 (diff is None or diff/60>=a[0]['launch_time']))
        errors = [mean(abs(e['rise']-p['target_m'])*1000 for e in group[:n])
                  if n else None for group in (a,b)]
        results.append(dict(seed=seed,n=n,mae_mm=errors,score=[len(a),len(b)],
            ticks=[x['ticks'],y['ticks']],full=[t['ticks']==p['cap'] and t['reason'] is None for t in (x,y)],
            launch_equal=start,first_flight_diff=fields,first_different_command=diff,
            launch_s=a[0]['launch_time'] if n else None,source=_hash(d/'wrist.json')))
    wins = sum(r['n']>=10 and r['mae_mm'][0]<r['mae_mm'][1] for r in results)
    avg = [mean(r['mae_mm'][i] for r in results) for i in range(2)] if all(r['n'] for r in results) else None
    survivors = [sum(r['full'][i] for r in results) for i in range(2)]
    matched = all(r['launch_equal'] and (not r['first_flight_diff'] or
                  (root==ROOT and r['first_flight_diff']==['gap'])) for r in results)
    passed = bool(matched and wins>=3 and avg and avg[0]<=.75*avg[1] and survivors[0]>=survivors[1])
    return dict(protocol=_hash(plan),pairs=results,average_mm=avg,wins=wins,survivors=survivors,
                matched=matched,passed=passed)


def report():
    for root,name in [(P.ROOT,'diagnosis'),(ROOT,'summary')]:
        result = compare(root)
        _write(ROOT/f'{name}.json',result)
        print(name,result['average_mm'],result['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

