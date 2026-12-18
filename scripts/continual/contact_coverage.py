"""Post hoc. Which archived strokes yield a table tool measurement?"""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import failed_transfer as study

trial = study.trial


def read(slot, row, files, extend):
    # Preserve the cue. For the delayed control, let the reader use all
    # subsequent public observations on this opening, even through termination.
    req = row['req']
    if extend:
        req = dict(req, clock=len(row['obs']))
    clean = dict(obs=row['obs'], req=dict(tick=req['tick'], clock=req['clock']))
    with patch.object(trial.table, 'load', return_value=dict(rows=[clean])):
        return trial.donor(slot, files)


def analyze():
    start = process_time()
    files = {Path(__file__), Path(trial.__file__), Path(study.__file__)}
    files.update(Path(m.__file__) for m in (trial.table, trial.table.data, trial.table.data.optical,
                                             trial.table.data.optical.sensor, trial.table.job.geometry))
    files.update([trial.test.snapshot.ROOT/'table.npz', trial.test.snapshot.ROOT/'checkpoint.json'])
    evidence = []
    for slot in range(3):
        rows = trial.table.load(trial.table.ROOT/f'live-{slot}.json.gz', files)['rows']
        for i, row in enumerate(rows):
            est, more = (read(slot, row, files, long) for long in (False, True))
            # Award and imposed roll enter only here, in the grader.
            evidence.append(dict(slot=slot, index=i, launch=row['id'], angle=float(np.rad2deg(trial.table.ANGLES[slot])),
                                 legal=bool(row['side']), hit=bool(row['hit']), estimate=est, extended=more))
    def group(subset):
        out = dict(total=len(subset))
        for name in ('estimate','extended'):
            errors = [abs(d['angle']-d[name]) for d in subset if d[name] is not None]
            out[name] = dict(count=len(errors), error=np.percentile(errors, [50, 90, 100]).tolist() if errors else None)
        return out
    groups = {k:group([d for d in evidence if d['legal']==value]) for k, value in [('wins', True), ('losses', False)]}
    groups['fault13'] = group([d for d in evidence if d['index']==13])
    for g, v in groups.items():
        print(g, v)
    print([r for r in evidence if r['index']==13])
    report = dict(rows=evidence, groups=groups, cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):trial.test.snapshot.digest(f) for f in files})
    (study.ROOT/'coverage.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    analyze()
