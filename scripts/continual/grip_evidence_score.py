"""CL1621. Verify the regenerated evidence and measure what changed in each strip."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import grip_evidence_play as run, grip_evidence as test


def load():
    source = run.ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(source.read_bytes()))
    for name,digest in data['pins'].items():
        assert digest==sha256(Path(name).read_bytes()).hexdigest()
    with run.gate.pinned() as modules:
        assert data['git']==modules.pins
        assert len(data['panels'])==len(data['cpu'])*2
        for j,panel in enumerate(data['panels']):
            room,clock = divmod(j,2)
            ref = json.loads(gzip.decompress(run.source(room).read_bytes()))['panels'][clock]
            assert panel['room']==room and panel['clock']==ref['clock']
            assert panel['panel_hash']==sha256(run.packed(ref)).hexdigest()
            for r,old,record in zip(panel['rows'],ref['rows'],ref['records'],strict=True):
                assert all(r[k]==old[k] for k in ('seed','offer','release','start','commands','powered'))
                obs = r['observation']
                assert obs['source']<obs['stamp']==old['history'][-1]['release']<=r['release']
                assert old['history'][-1]['checks']==1 and old['history'][-1]['cue']==r['cue']
                assert r['start'] is None or r['release']<=r['start']
                if r['offer']==8:
                    assert record['level'] is None and r['start'] is None
                    assert all(t['issued']==record['prefix']['origin'] for t in record['trace'])
                for variant in run.VARIANTS:
                    evidence = r['probes'][variant]
                    before,after = (run.decoded(evidence[k]) for k in ('before','after'))
                    rebuilt = run.evidence(before,after,obs['down'])
                    assert rebuilt=={k:v for k,v in evidence.items() if k not in ('before','after')}
                raw = r['probes']['raw']
                assert raw['reason'] is None and not raw['attached']
                assert all(obs[k]==raw[k] for k in ('texture','outline','attached'))
    return data


def movement(r,removed,tiles):
    """Diagnostic mean change in a layer's pixel contribution at held coordinates."""
    layers = []
    for at in ('before','after'):
        full,masked = [run.decoded(r['probes'][k][at]) for k in ('raw',removed)]
        assert full[1]==masked[1]
        layers.append(full[0].astype(float)-masked[0])
    delta = abs(layers[1]-layers[0])
    return float(np.mean([delta[start:end,left:right].mean() for left,right,start,end in tiles]))


def inspect(rows,kind):
    probes = [r['probes'][kind] for r in rows]
    def counts(key):
        return dict(Counter(p[key] or 'none' for p in probes))
    def margins(name):
        available = []
        missing = Counter()
        for p in probes:
            for match in p[name]:
                if 'missing' in match:
                    missing[match['missing']] += 1
                else:
                    available.append(match)
        margins = [m['moving']-m['fixed'] for m in available]
        return dict(valid=len(available),missing=dict(missing),
                    peak_gain=max(margins,default=None),median_gain=median(margins) if margins else None,
                    strong_moving=sum(m['moving']>.78 for m in available),
                    margin=sum(v>.045 for v in margins))
    result = dict(n=len(rows),fingers=counts('original_vote'),motion=counts('reason'),
                  texture=sum(p['texture'] is not None for p in probes),
                  outline=sum(p['outline'] is not None for p in probes),
                  extra_test=counts('lower_vote'),original=margins('original'),lower=margins('lower'))
    if kind=='raw':
        for removed in ('no_hand','no_ball'):
            result[removed] = {key:median(movement(r,removed,tiles) for r in rows)
                               for key,tiles in [('upper',test.ORIGINAL[:1]),('side',test.ORIGINAL[1:]),
                                                  ('lower',test.LOWER)]}
    return result


def group(rows):
    kept = [r for r in rows if not r['probes']['raw']['veto']]
    return dict(cues=len(rows),retained=len(kept),
                starts=sum(r['start'] is not None for r in rows),
                retained_starts=sum(r['start'] is not None for r in kept),
                hits=sum(r['powered'] for r in rows),retained_hits=sum(r['powered'] for r in kept),
                suppressed=[r['seed'] for r in rows if r['probes']['raw']['veto']])


def score(data):
    panels = data['panels']
    rows = [r for p in panels for r in p['rows']]
    cohorts = dict(drops=[r for r in rows if r['offer']!=8],held=[r for r in rows if r['offer']==8])
    checks = {k:{v:inspect(rs,v) for v in run.VARIANTS} for k,rs in cohorts.items()}
    by_clock = {}
    for clock in ('locked','uniform'):
        roster = [r for p in panels if p['clock']==clock for r in p['rows']]
        by_clock[clock] = {str(j):group([r for r in roster if r['offer']==j]) for j in (0,1,8)}
    files = (run.ROOT/'results.json.gz',Path(__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(pins=pins,commands=sum(r['commands'] for r in rows),outcomes=by_clock,checks=checks)


if __name__=='__main__':
    output = score(load())
    target = run.ROOT/'summary.json'
    if target.exists():
        assert output==json.loads(target.read_bytes())
    else:
        with target.open('x') as f:
            json.dump(output,f,indent=2,allow_nan=False)
            f.write('\n')
    print(json.dumps(output,indent=2))
