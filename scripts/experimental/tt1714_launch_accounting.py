"""Retrospective decomposition of first-launch speed discrepancy. Evaluation only."""
from math import sqrt
from pathlib import Path
from statistics import mean
import json
import gzip
import hashlib

ROOT = Path('artifacts/tt1714_launch_accounting')
DATA = Path('artifacts/tt1712_downward_response')


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def analyze():
    p = json.loads((DATA/'protocol.json').read_text())
    report = json.loads((DATA/'summary.json').read_text())
    assert report['protocol']==digest(DATA/'protocol.json')
    rows = []
    for pair in report['rows']:
        for arm in p['arms']:
            f = DATA/f"{pair['seed']}-{arm}.json.gz"
            r = pair[arm]
            assert digest(f)==r['source']
            with gzip.open(f,'rt') as stream:
                z = json.load(stream)
            t = z['trial']
            contact = next(v for v in t['events'] if v['kind']=='contact')
            first = next(v for v in t['events'] if v['kind']=='bounce')
            speed = -contact['incoming'][2]
            launch = first['launch_vz']
            u,limited = r['requests'][-1]
            e = z['state']['bounce']['e']
            aim = sqrt(2*z['state']['bounce']['g']*p['target'])
            predicted = e*speed+(1+e)*limited
            bound = (1+e)*(limited-u)
            incoming = e*speed+(1+e)*u-aim
            residual = launch-predicted
            assert abs(incoming+bound+residual-(launch-aim))<1.e-10
            rows.append(dict(seed=pair['seed'],arm=arm,incoming=incoming,bound=bound,
                residual=residual,excess=launch-aim,request=limited,encoder=r['encoder_mps']))
    groups = {}
    for arm in p['arms']:
        g = [r for r in rows if r['arm']==arm]
        groups[arm] = dict(clipped=sum(r['bound']>0 for r in g),
            **{k:mean(r[k] for r in g) for k in
               ('incoming','bound','residual','excess','request','encoder')})
    return dict(source=digest(DATA/'summary.json'),code=digest(Path(__file__)),rows=rows,groups=groups)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    out = analyze()
    (ROOT/'summary.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(out['groups'])
