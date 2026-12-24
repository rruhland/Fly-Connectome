"""CL756. Compare bounded motor against CL755 and its matched learning controls."""
from hashlib import sha256
import json
from pathlib import Path
from . import bounded_start as study, lift_interval_score as audit


def main():
    groups,hashes=audit.load(study)
    ref=json.loads((study.panel.ROOT/'results.json').read_text())
    for path,h in ref['hashes'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
    for k in ['center','drift']:
        groups[k]=ref['groups'][k]
    scores,effects=audit.report(groups,dict(online=['center','drift','frozen','broken']))
    d=effects['online']
    s=d['center']
    checks=dict(behavior=s['net']>=3 and s['pair_trim']>0 and s['pair_flex']>0 and s['triple']>0
                and s['pair_losses']<=1 and d['drift']['net']>0 and not scores['online']['early'],
                motion=audit.movement(scores['online'],scores['center']),
                learning=all(d[k]['net']>=2 and d[k]['pair_trim']>0 and d[k]['triple']>0
                             for k in ('frozen','broken')))
    print(checks)
    result=dict(groups=groups,scores=scores,checks=checks,effects=effects,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
