"""CL1643. Blind replay first, load the removed detections only for grading."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import wrist_bridge as model

ROOT = Path('artifacts/cl1643_wrist_bridge')
LOCK = '70f3502ca0dc7b4f5c3eaae64797394b40c0dbabf3dee104378dcc6396e52874'
TRAIN = Path('artifacts/cl1530_stopping_play')
TEST = Path('artifacts/cl1642_flicker_play')


def replay(files):
    paths = [TRAIN / f'uniform-instant-{g}.json.gz' for g in range(4)]
    blind = [TEST / f'cap-{g}.json.gz' for g in range(4)]
    files.extend(paths + blind)

    def read(p):
        return json.loads(gzip.decompress(p.read_bytes()))

    old = [read(p) for p in paths]
    testing = [read(p) for p in blind]
    identities = [r['seed'] for history in old + testing for r in history]
    assert len(set(identities)) == len(identities) == 40
    bank = [[model.examples(model.views(r)) for r in group] for group in old]
    return [model.history(bank, g, batch) for g, batch in enumerate(testing)]


def grade(histories, files):
    masked, missing = [], []
    for g, item in enumerate(histories):
        path = TEST / f'cost-cap-{g}.json'
        files.append(path)
        log = json.loads(path.read_bytes())
        source = TEST / f'cap-{g}.json.gz'
        assert log['pins'][str(source)] == sha256(source.read_bytes()).hexdigest()
        challenged = 0
        for i, (r, batch) in enumerate(zip(item['offers'], log['log'], strict=True)):
            active = [t for t in batch if t['remove']]
            for j, t in enumerate(active):
                case = dict(g=g, seed=r['seed'], offer=i, challenge=challenged, index=j, stamp=t['stamp'])
                if t['mark'] is None:
                    missing.append(dict(**case, reason='absent before masking'))
                    continue
                pair = [q for q in r['rows'] if q['stamp'] == t['stamp'] and q['read'] == t['read']]
                if not pair:
                    missing.append(dict(**case, reason='unpaired'))
                    continue
                q, = pair
                assert q['absent'] and not q['learn'] and r['end'] < q['read']
                masked.append(dict(**case, target=t['mark'][1], receipt=q))
            challenged += bool(active)
    return masked, missing


def metrics(rows):
    y = np.array([r['target'] for r in rows])
    held = np.array([r['receipt']['radius'] for r in rows])
    p = {k: np.array([r['receipt']['predictions'][k] for r in rows])
         for k in rows[0]['receipt']['predictions']}
    group = np.array([r['g'] for r in rows])
    out = {}
    for m, v in p.items():
        err = abs(v - y)
        delta = err - abs(p['carry'] - y)
        out[m] = dict(n=len(y), pixels=err.mean(), radii=(err / held).mean(),
                      within=int(sum(err <= held)), max=err.max(),
                      direction=int(sum((v - p['last']) * (y - p['last']) > 0)),
                      won=int(sum(delta > 1.e-9)), lost=int(sum(delta < -1.e-9)),
                      omit=[delta[group != k].mean() if (group != k).any() else None
                            for k in range(4)])
    return out


def main(dest=ROOT / 'results.json.gz'):
    if dest.exists():
        raise FileExistsError(dest)
    files = [ROOT / 'PROTOCOL.md', Path(model.__file__), Path(__file__)]
    assert sha256(files[0].read_bytes()).hexdigest() == LOCK
    histories = replay(files)
    rows, missing = grade(histories, files)
    assert len(rows) + len(missing) == 24
    panels = dict(all=rows)
    for key in ('challenge', 'offer', 'index'):
        for k in (0, 1):
            panels[f'{key}_{k}'] = [r for r in rows if min(1, r[key]) == k]
    for g in range(4):
        panels[f'group_{g}'] = [r for r in rows if r['g'] == g]
    stats = {k: metrics(v) for k, v in panels.items() if v}
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    with dest.open('xb') as f:
        obj = dict(pins=pins, histories=histories, rows=rows, missing=missing, stats=stats, cpu=process_time())
        f.write(gzip.compress(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False).encode(), mtime=0))
    print('missing', missing)
    print(list(stats['all']))
    for k, vals in stats.items():
        print(k, len(panels[k]), [round(x['pixels'], 2) for x in vals.values()])
    print('cpu', process_time())


if __name__ == '__main__':
    main()
