"""CL1644. Keep the precision learned during practice across camera changes."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import wrist_bridge as model
from . import wrist_bridge_score as ref

ROOT = Path('artifacts/cl1644_wrist_precision')
EXTRA = Path('artifacts/cl1613_camera_brake')
LOCK = 'f49201b0db3a4ce4b479125c0fe0d3e11e722c4f99631f315e42bacdb1ed6864'


def initialize(prior):
    mu = prior.fit()
    full = deepcopy(prior)
    third = deepcopy(prior)
    third.gram /= 3
    third.rhs /= 3
    uniform = model.Memory(mu)
    scale = np.trace(full.gram) / np.trace(uniform.gram)
    uniform.gram *= scale
    uniform.rhs *= scale
    return dict(carry=model.Memory(mu), frozen=model.Memory(mu), cold=model.Memory(),
                full=full, third=third, isotropic=uniform)


def mask(data, pattern):
    """Return a new stream of public views plus a private score sheet."""
    hidden = ((0,), (0, 2), (0, 1, 2))[pattern]
    start = next(i for i, row in enumerate(data) if row[0] >= .200)
    assert start >= 12 and start + max(hidden) < len(data)
    blind = list(data)
    sheet = []
    for offset in hidden:
        i = start + offset
        stamp, read, mark, wrist, arm = data[i]
        sheet.append(dict(stamp=stamp, read=read, mark=mark, remove=True))
        blind[i] = stamp, read, None, wrist, arm
    return blind, sheet


def predict(records, prior, g, replay):
    models = initialize(prior)
    forecasts, labels = [], []
    assert records[-1]['offer'] == 8
    for r in records:
        data = model.views(r)
        if not replay and r['offer'] != 8:
            data, sheet = mask(data, (r['offer'] + g) % 3)
            labels.append(sheet)
        else:
            labels.append([])
        examples = model.examples(data)
        forecasts.append(dict(seed=r['seed'], end=examples['end'], rows=model.issue(examples, models)))
    return dict(offers=forecasts, practice=prior.count), labels


def score(histories, labels):
    rows, missing = [], []
    for g, item in enumerate(histories):
        for i, (r, sheet) in enumerate(zip(item['offers'], labels[g], strict=True)):
            if i == len(item['offers']) - 1:
                assert not sheet
            for j, t in enumerate(sheet):
                case = dict(g=g, seed=r['seed'], offer=i, index=j, stamp=t['stamp'])
                if t['mark'] is None:
                    missing.append(dict(**case, reason='absent before masking'))
                    continue
                pair = [q for q in r['rows'] if q['stamp'] == t['stamp'] and q['read'] == t['read']]
                if not pair:
                    missing.append(dict(**case, reason='unpaired'))
                    continue
                q, = pair
                assert q['absent'] and not q['learn'] and q['read'] > r['end']
                rows.append(dict(**case, receipt=q, target=t['mark'][1]))
    return rows, missing


def read(p, files):
    files.append(p)
    return json.loads(gzip.decompress(p.read_bytes()))


def run(files):
    practice = [read(ref.TRAIN / f'uniform-instant-{g}.json.gz', files) for g in range(4)]
    seeds = [r['seed'] for history in practice for r in history]
    bank = [[model.examples(model.views(r)) for r in group] for group in practice]
    priors = [model.prior(bank, g, 'carry') for g in range(4)]
    output = {}
    for panel in ('cap', 'mixed', 'inward'):
        replay = panel == 'cap'
        source = ref.TEST if replay else EXTRA
        histories, labels = [], []
        for g in range(4):
            records = read(source / f'{panel}-{g}.json.gz', files)
            seeds.extend(r['seed'] for r in records)
            h, l = predict(records, priors[g], g, replay)
            histories.append(h)
            labels.append(l)
        if replay:
            rows, missing = ref.grade(histories, files)
            prior_rows = read(ref.ROOT / 'results.json.gz', files)['rows']
            for r, old in zip(rows, prior_rows, strict=True):
                assert (r['seed'], r['stamp'], r['target']) == (old['seed'], old['stamp'], old['target'])
                for key in ('frozen', 'carry', 'cold'):
                    np.testing.assert_allclose(r['receipt']['predictions'][key],
                                               old['receipt']['predictions'][key], atol=1e-9, rtol=0.)
        else:
            rows, missing = score(histories, labels)
        metrics = ref.metrics(rows)
        omitted = [ref.metrics([r for r in rows if r['g'] != g]) for g in range(4)]
        output[panel] = dict(histories=histories, rows=rows, missing=missing, metrics=metrics,
                             omitted=omitted)
    assert len(set(seeds)) == len(seeds)
    return output


def main(dest=ROOT / 'results.json.gz'):
    if dest.exists():
        raise FileExistsError(dest)
    files = [ROOT / 'PROTOCOL.md', Path(model.__file__), Path(ref.__file__), Path(__file__)]
    assert sha256(files[0].read_bytes()).hexdigest() == LOCK
    start = process_time()
    panels = run(files)
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    out = dict(pins=pins, panels=panels, cpu=process_time() - start)
    with dest.open('xb') as f:
        f.write(gzip.compress(json.dumps(out, default=lambda x: x.tolist(), allow_nan=False).encode(), mtime=0))
    for name, p in panels.items():
        print(name, len(p['rows']), len(p['missing']))
        for k, m in p['metrics'].items():
            print(k, round(m['pixels'], 3), m['within'], m['direction'], round(m['max'], 1),
                  [round(o[k]['pixels'], 2) for o in p['omitted']])
    print('cpu', out['cpu'])


if __name__ == '__main__':
    main()
