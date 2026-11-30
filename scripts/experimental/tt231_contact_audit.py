"""Post-fit grading only: native contact metadata never trains the law."""
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt231_contact_transfer import ROOT, HELD, design
from .tt231_other_contact import SOURCE


def alignment(rows, sources, own):
    errors, misses = [], []
    for r in rows:
        actual = sources[r['release']]
        hits = [e for e in actual['events'] if e['kind'] == 'contact'
                and e.get('side') == (1 if own else -1)]
        e = min(hits, key=lambda e: abs(e['time']-r['time'])) if hits else None
        if e is None or abs(e['time']-r['time']) > .05:
            misses.append(dict(release=r['release'], optical_time=r['time']))
            continue
        errors.append(dict(release=r['release'], optical_time=r['time'],
            actual_contact_time=e['time'], time_error_ms=1000*(r['time']-e['time']),
            patch_error_mm=1000*float(np.linalg.norm(np.asarray(r['center'])-e['location']))))
    return dict(measured=len(rows), matched=len(errors), unmatched=misses,
        median_abs_time_error_ms=float(np.median([abs(r['time_error_ms']) for r in errors])),
        median_patch_error_mm=float(np.median([r['patch_error_mm'] for r in errors])), rows=errors)


def main():
    clock, cpu = monotonic(), process_time()
    result = _read(ROOT/'transfer.json')
    source = _read(SOURCE)
    held = _read(HELD)
    training = {c['id']: r for c, r in zip(source['cards'], source['rows'], strict=True)}
    testing = {c['id']: r for c, r in zip(held['cards'], held['rows'], strict=True)}
    rows = result['held_own_measurements']
    components = {}
    for name, model in result['held_own_models'].items():
        coefficients = np.asarray(model['coefficients'])
        errors, normal = [], []
        for r in rows:
            predicted = np.asarray(r['incoming'])+design(r)@coefficients
            errors.append(predicted-r['outgoing'])
            normal.append(r['body']['normal'])
        errors, normal = np.asarray(errors), np.asarray(normal)
        projected = np.sum(errors*normal, axis=1)
        tangent = errors-projected[:, None]*normal
        components[name] = dict(normal_mae_mps=float(np.mean(abs(projected))),
            tangent_mean_vector_error_mps=float(np.mean(np.linalg.norm(tangent, axis=1))))
    out = dict(schema='tt231_postfit_audit_v1',
        sources={str(p): _hash(p) for p in [Path(__file__), ROOT/'transfer.json', SOURCE, HELD]},
        scope='Independent grading AFTER sealed public fit. Native referee contact times/patches only validate measured kink localization. They do not select training/held rows, align fit windows, tune coefficients, or enter an actor. Error components use the public/encoder-derived held own normals. No new parameter/model, native rollout or render.',
        practice_far=alignment(result['far_measurements'], training, False),
        practice_own=alignment(result['own_practice_measurements'], training, True),
        held_own=alignment(rows, testing, True),
        held_own_error_components=components,
        new_native_control_ticks=0, new_renders=0,
        wall_seconds=monotonic()-clock, cpu_seconds=process_time()-cpu)
    _write(ROOT/'postfit-audit.json', out)
    print({k: {a: b for a, b in out[k].items() if a != 'rows'}
           for k in ('practice_far', 'practice_own', 'held_own')})
    print(components)


if __name__ == '__main__':
    main()
