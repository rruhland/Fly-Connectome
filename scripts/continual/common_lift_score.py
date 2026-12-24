"""CL761. Score each delivered trajectory and both registered ablations."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from . import common_lift as study, lift_interval_score as audit


def requests(row):
    t=row['trace']
    reads=[p['readout'] for p in t if p.get('readout') is not None]
    exceeded=sum(abs(p['speed'])>.30569089266085436 for p in reads)
    hits=[]
    for h in row['contacts'][1:3]:
        # Grade first upward reference in the 167 ms before each hit.
        period=[p for p in t if 0<h['time']-p['i']/30<=.167]
        lift=next((p for p in period if sum(p['issued'][1:4])<
                   sum(t[p['i']+14]['issued'][1:4])-.0001),None)
        hits.append(None if lift is None else 1000*(h['time']-lift['i']/30))
    return dict(seed=row['seed'],role=row['role'],flex=row['flex'],count=len(reads),
                above=exceeded,up_ms=hits)


def gate(ref):
    return (ref['net']>=3 and ref['triple']>=2 and ref['pair_losses']<=2 and
            min(ref['pair_trim'],ref['triple_trim'],ref['pair_flex'])>0)


def main():
    groups,hashes=audit.load(study)
    ref=json.loads((study.old.ROOT/'results.json').read_text())
    logs=[]
    for path,h in {**hashes,**ref['hashes']}.items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
        for row in audit.motor.play.read(Path(path)):
            if row['role'] in (*study.ROLES,'mean','drift'):
                logs.append(requests(row))
    for k in ['mean','drift']:
        groups[k]=ref['groups'][k]
    comparisons={k:['mean','drift']+(['cap','full'] if k=='gradual' else []) for k in study.ROLES}
    scores,effects=audit.report(groups,comparisons)
    checks,details={},{}
    for k,g in groups.items():
        data=[r for r in logs if r['role']==k]
        assert len(data)==len(g)
        lead=[x for r in data for x in r['up_ms'] if x is not None]
        details[k]=dict(requests=sum(r['count'] for r in data),above=sum(r['above'] for r in data),
                        observed=len(lead),median_lead_ms=median(lead),
                        rises=[median(r['contacts'][j][1] for r in g if len(r['contacts'])>j) for j in (1,2)])
        if k in study.ROLES:
            checks[k]=dict(behavior=all(gate(effects[k][r]) for r in ['mean','drift']) and not scores[k]['early'],
                           motion=audit.movement(scores[k],scores['drift']))
    print(details,checks)
    result=dict(scores=scores,checks=checks,effects=effects,groups=groups,hashes=hashes,
                details=details,requests=logs)
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
