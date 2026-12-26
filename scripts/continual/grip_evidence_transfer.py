"""CL1621. The same veto on CL1624 held, missing and withdrawing hands."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import cv2

from . import swept_support_images as data, swept_support_score as grade
from . import grip_evidence as test, grip_evidence_play as source

ROOT = source.ROOT


def intersect(ready,research):
    if ready is None or research is None:
        return None
    return max(ready,research)


def case(modules,model,g,old):
    checks = {}
    grip = sys.modules['scripts.continual.bounce_grip'].Grip
    compare = grip.compare
    def measure(self,t,stamp,down,before,after):
        row = compare(self,t,stamp,down,before,after)
        if row is not None:
            assert stamp<t and t not in checks
            probes = test.scores(before,after,down,test.LOWER)
            checks[t] = dict(source=stamp,stamp=t,down=down,scores=probes,
                             veto=test.veto(before,after,down))
        return row

    with patch.object(grip,'compare',measure):
        r = data.render(g,old['kind'],model,modules)
    for name in ('prefix','history','timeline','research','ready','ready_stamp','research_stamp',
                 'seed','kind','release','deadline'):
        assert json.loads(json.dumps(r[name],allow_nan=False))==old[name],name
    current = checks.get(r['ready_stamp'])
    raw = r['ready']
    kept = None if current and current['veto'] else raw
    outcomes = dict(raw=raw,lower=kept,raw_both=intersect(raw,r['research']),
                    lower_both=intersect(kept,r['research']))
    return dict(seed=r['seed'],kind=r['kind'],ready=raw,research=r['research'],check=current,
                grade={k:grade.grade(r,t) for k,t in outcomes.items()})


def summary(rows):
    return {k:dict(Counter(r['grade'][k] for r in rows)) for k in rows[0]['grade']}


def main():
    cv2.setNumThreads(1)
    paths = [ROOT/'TRANSFER.md',Path(__file__),Path(test.__file__),Path(data.__file__),Path(grade.__file__)]
    model = data.panel.residual.fit(data.panel.residual.pairs()[:4],False)
    costs,rows = [],[]
    with data.ready_gate.pinned() as modules:
        for g in range(4):
            if costs and process_time()+1.1*max(costs)>85:
                break
            start = process_time()
            path = data.ROOT/f'room-{g}.json.gz'
            paths.append(path)
            old = json.loads(gzip.decompress(path.read_bytes()))
            assert [r['kind'] for r in old['rows']]==list(data.KINDS)
            assert all(old['pins'][k]==v for k,v in modules.pins.items())
            rows.extend(case(modules,model,g,r) for r in old['rows'])
            costs.append(process_time()-start)
            print(g,process_time(),summary(rows),flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    report = dict(pins=pins,rows=rows,total=summary(rows),
                  kinds={k:summary([r for r in rows if r['kind']==k]) for k in data.KINDS})
    target = ROOT/'transfer.json'
    if target.exists():
        old = json.loads(target.read_bytes())
        old.pop('cpu')
        assert report==old
    else:
        report['cpu'] = costs
        with target.open('x') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    main()
