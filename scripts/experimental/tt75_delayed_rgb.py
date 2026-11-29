"""Preliminary delayed-RGB reliability test, without plant or reward labels.

Both camera states use the same short Taylor extrapolator and causal optical
acceleration. This isolates public p/v reliability, not the actor's spin/contact
forward model. A positive result alone cannot authorize motor deployment.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np

HORIZONS = np.array([1, 2, 4]) / 60


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else path.open()) as stream:
        return json.load(stream)


def _write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, separators=(',', ':')) + '\n')


def samples(path):
    data = _read(path)
    result = []
    for card, row in zip(data['cards'], data['rows']):
        # Public allowlist only. Events, placements, scores and simulator audit
        # arrays are never inspected. Release ID is used only for partitioning.
        observer = row['forward_observer']
        points = {round(p['time'] * 120): np.asarray(p['point'], dtype=float)
                  for p in observer['public_points'] if p['point'] is not None}
        for d in observer['decisions']:
            if d['forward_source'] != 'upgraded' or d['prior'] is None:
                continue
            old, new = np.asarray(d['prior']), np.asarray(d['belief'])
            if not (old[4] < -.85 and new[4] < -.85):
                continue
            step = d['tick'] * 2
            before = [(k, points[k]) for k in range(step - 8, step + 1) if k in points]
            future = [points.get(step + int(round(h * 120))) for h in HORIZONS]
            if len(before) < 6 or any(p is None for p in future):
                continue
            t = (np.array([k for k, _ in before]) - step) / 120
            xyz = np.array([p for _, p in before])
            design = np.column_stack((np.ones(len(t)), t, .5 * t*t))
            # Weak acceleration prior shared by both predictions. Only past
            # public images fit it; the future three samples are targets only.
            normal = design.T @ design / .0005**2
            normal[2, 2] += 1 / 15**2
            rhs = design.T @ xyz / .0005**2
            rhs[2] += np.array([0., 0., -9.81]) / 15**2
            acc = np.linalg.solve(normal, rhs)[2].clip(-200, 200)
            predictions = np.array([state[:3] + HORIZONS[:, None] * state[3:]
                + .5 * HORIZONS[:, None]**2 * acc for state in (old, new)])
            errors = np.linalg.norm(predictions - np.array(future)[None, :, :], axis=2)
            delta = new - old
            feature = np.r_[old, delta, abs(delta), acc / 10]
            result.append(dict(release=card['id'], tick=d['tick'],
                feature=feature, error=errors,
                search_window=bool(-1.62 < old[1] < -.49 and old[2] > .77),
                target=float(np.log((errors[1].mean() + .0003) /
                    (errors[0].mean() + .0003)).clip(-4, 4))))
    return result


def learn(rows):
    x = np.array([r['feature'] for r in rows])
    center, scale = x.mean(0), np.maximum(x.std(0), .001)
    design = np.c_[np.ones(len(x)), np.clip((x-center)/scale, -8, 8)]
    labels = np.array([r['target'] for r in rows])
    groups, counts = np.unique([r['release'] for r in rows], return_counts=True)
    weights = np.array([1 / counts[np.flatnonzero(groups == r['release'])[0]] for r in rows])
    regularizer = .1 * np.eye(design.shape[1])
    regularizer[0, 0] = 1.e-8
    beta = np.linalg.solve(design.T @ (weights[:, None] * design) + regularizer,
        design.T @ (weights * labels))
    return center, scale, beta


def assess(train, held):
    center, scale, beta = learn(train)
    x = np.array([r['feature'] for r in held])
    predicted = np.c_[np.ones(len(x)), np.clip((x-center)/scale, -8, 8)] @ beta
    chosen = (predicted < 0).astype(int)
    results = []
    for release in sorted({r['release'] for r in held}):
        ids = np.array([i for i, r in enumerate(held) if r['release'] == release])
        e = np.array([held[i]['error'] for i in ids])
        selected = e[np.arange(len(ids)), chosen[ids]]
        results.append(dict(release=release, samples=len(ids),
            old_mean_mm=(1000*e[:, 0].mean(0)).tolist(),
            dense_mean_mm=(1000*e[:, 1].mean(0)).tolist(),
            selected_mean_mm=(1000*selected.mean(0)).tolist(),
            retrospective_oracle_mean_mm=(1000*e.min(axis=1).mean(0)).tolist(),
            selected_dense=int(chosen[ids].sum())))
        near = np.array([held[i]['search_window'] for i in ids])
        if near.any():
            results[-1]['search_window'] = dict(samples=int(near.sum()),
                old_mean_mm=(1000*e[near, 0].mean(0)).tolist(),
                dense_mean_mm=(1000*e[near, 1].mean(0)).tolist(),
                selected_mean_mm=(1000*selected[near].mean(0)).tolist(),
                retrospective_oracle_mean_mm=(1000*e[near].min(axis=1).mean(0)).tolist())
    return results


def main(train_path, test_path, out):
    started, cpu = monotonic(), process_time()
    training = samples(train_path)
    if test_path is None:
        rows = []
        for release in sorted({r['release'] for r in training}):
            rows.extend(assess([r for r in training if r['release'] != release],
                [r for r in training if r['release'] == release]))
        scope = 'Leave-one-release-out, known diagnostic tapes; no independent motor evidence.'
    else:
        seen = {r['release'] for r in training}
        testing = [r for r in samples(test_path) if r['release'] not in seen]
        rows = assess(training, testing)
        scope = 'Fixed known-diagnostic training; entirely disjoint test release IDs, no reward labels.'
    result = dict(schema='tt75_delayed_public_rgb_reliability_v1',
        sources={str(p): _hash(p) for p in (train_path, test_path) if p is not None},
        horizons_seconds=HORIZONS.tolist(), rows=rows, scope=scope,
        aggregate_equal_release={name: np.mean([r[name] for r in rows], axis=0).tolist()
            for name in ('old_mean_mm', 'dense_mean_mm', 'selected_mean_mm', 'retrospective_oracle_mean_mm')},
        search_window_equal_release={name: np.mean([r['search_window'][name] for r in rows if 'search_window' in r], axis=0).tolist()
            for name in ('old_mean_mm', 'dense_mean_mm', 'selected_mean_mm', 'retrospective_oracle_mean_mm')},
        analysis_source_sha256=_hash(Path(__file__)),
        wall_seconds=monotonic()-started, cpu_seconds=process_time()-cpu,
        native_control_ticks=0,
        limitation='Shared causal Taylor acceleration, not the actual actor transition model. Legacy angular belief was not retained, so this cannot verify spin/contact scoring or justify controller promotion. All future images are delayed labels only. Fixed weighted ridge, no hyperparameter or feature sweep.')
    _write(out, result)
    print(result['aggregate_equal_release'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    main(args.train, args.test, args.out)
