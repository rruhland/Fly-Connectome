"""Paired optical error summaries; missing forecasts never become zero error."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/tt75/forward-only')


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def paired(rows, modes, key, horizon=None):
    kept = []
    for row in rows:
        errors = [row['modes'][mode][key] if horizon is None else row['modes'][mode][key][horizon]
                  for mode in modes]
        if all(error is not None for error in errors):
            kept.append((row['release'], np.asarray(errors)))
    if not kept:
        return dict(samples=0, modes={})
    values = np.asarray([v for _, v in kept])
    releases = np.asarray([g for g, _ in kept])
    return dict(samples=len(kept), releases=len(set(releases)), modes={mode: dict(
        mean_abs_xyz_mm=(1000*np.abs(values[:, j]).mean(0)).tolist(),
        mean_distance_mm=float(1000*np.linalg.norm(values[:, j], axis=1).mean()),
        equal_release_abs_xyz_mm=(1000*np.mean([np.abs(values[releases == g, j]).mean(0)
            for g in sorted(set(releases))], axis=0)).tolist()) for j, mode in enumerate(modes)})


def main():
    source, optical = ROOT/'factorial.json', ROOT/'fresh-dense-screen8.json.gz'
    data, paid = read(source), read(optical)
    rows = data['rows']; modes = list(data['summary'])
    horizons = (1, 2, 4, 8, 16, 32)
    delayed, before = {}, {}
    for j, h in enumerate(horizons):
        delayed[str(h)] = paired(rows, modes, 'errors_xyz_m', j)
        eligible = []
        for row in rows:
            d = next(d for d in paid['rows'][row['game']]['placements']['delivered'] if d['leg']==row['leg'])
            contact = d['near_contact']
            if contact is None or (row['tick']+h)/60 < contact['time']:
                eligible.append(row)
        before[str(h)] = paired(eligible, modes, 'errors_xyz_m', j)
    effects = []
    for a, b in ((modes[0], modes[1]), (modes[0], modes[2]), (modes[1], modes[3]), (modes[2], modes[3])):
        changed = []
        for row in rows:
            x, y = row['modes'][a]['legal'], row['modes'][b]['legal']
            if x != y:
                changed.append(dict(release=row['release'], leg=row['leg'], actual_landed=row['actual_landed'],
                    before=x, after=y, classification_repaired=y==row['actual_landed']))
        effects.append(dict(before=a, after=b, changed=changed,
            repaired=sum(r['classification_repaired'] for r in changed),
            broken=sum(not r['classification_repaired'] for r in changed)))
    result = dict(schema='tt75_factorial_paired_error_report_v1',
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, optical, Path(__file__))},
        recognition=data['summary'], supported_offers=len(rows), unsupported_offers=len(data['unsupported_offers']),
        common_reception=paired(rows, modes, 'reception_error_xyz_m'),
        delayed_control_horizons=delayed, before_physical_contact=before, classification_effects=effects,
        actual_plant_steps=0, nominal_cpu_seconds=data['cpu_seconds'], nominal_wall_seconds=data['wall_seconds'],
        scope='Four initial public states share the same observed body and actual future issued references. This is a conditional transition/recognition audit, not four deployed policies. Error comparisons intersect finite observed labels AND all four finite predictions; sparse near-contact crops limit precision. No reward or evaluator state is a model input. Offer-level results and equal-release errors are both retained.')
    (ROOT/'factorial-summary.json').write_text(json.dumps(result, separators=(',', ':'))+'\n')
    print('reception', result['common_reception'])
    print('precontact8', before['8'])


if __name__ == '__main__':
    main()
