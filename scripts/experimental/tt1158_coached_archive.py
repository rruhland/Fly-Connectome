"""Add verified practice repairs from the same launches and camera cues as TT1155."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1157_collection_transfer as C

A, B = C.A, C.B
ROOT = Path('artifacts/tt1158_coached_archive')
LESSONS = ROOT / 'coached.npz'
SUMMARY = ROOT / 'summary.json'
STUDIES = (875, 922, 938, 953, 990)


def demonstrated(path, study, points, index, public, gain):
    z = A.load(path)
    c = z['case']
    if not z['replay']['legal'] or c.get('paid'):
        return
    if study == 953:
        job = c['job']
        key = (job['f'], job['j'])
        leg, start, h0 = c['k'], z['t0'], 1
        assert z['receipt'] == z['expected']
    else:
        key = (c['origin'], c['point'])
        leg, start, h0 = c['leg'], z['onset'], 14
    point_id = points[key]
    row = index[(point_id, leg)]
    source = A.load(key[0])
    pt = source.get('point') or source['points'][key[1]]
    w = pt['windows'][leg]
    offset = w['t'] + 6 - start
    assert offset >= 0 and not public['paid'][row]
    # Take only the teacher's own feedback trace. In most cases it already
    # moved before +6, so its starting posture differs from the original.
    ticks = z['history'][h0+offset-6:h0+len(z['tape'])]
    assert ticks[6]['x'] == w['ticks'][6]['x']
    np.testing.assert_allclose(A.optics.views(np.array([ticks[6]['x']]))[0],
                               public['key'][row], rtol=0, atol=1.e-11)
    actions = [None]*6 + z['tape'][offset:]
    assert len(actions) == len(ticks) > 6
    drive = A.drive(gain, dict(t=0, ticks=ticks), actions)
    return row, offset, drive


def build():
    ROOT.mkdir(exist_ok=True)
    Adata = A.load(A.SUMMARY)
    points = {(p['source'], p['point']):i for i,p in enumerate(Adata['points'])}
    with np.load(A.PUBLIC) as f:
        public = dict(f)
    with np.load(A.TRAIN) as f:
        gain = f['gain']
    history = A.load(B.PLAN)
    assert all(A.digest(f) == h for f,h in history['pins'].items())
    index = {(int(i),int(k)):j for j,(i,k) in enumerate(zip(public['episode'], public['leg'], strict=True))}
    files = [Path(__file__), B.PLAN, B.SELECTED, A.SUMMARY, A.PUBLIC, A.TRAIN]
    seen, kept, repeated = set(), [], []
    tapes = []
    for study in STUDIES:
        folder, = ROOT.parent.glob(f'tt{study}_*')
        paths = sorted(folder.glob('*-??.json.gz'))
        assert paths
        for path in paths:
            files.append(path)
            item = demonstrated(path, study, points, index, public, gain)
            if item is None:
                continue
            row, offset, drive = item
            if row in seen:
                repeated.append(dict(source=str(path), row=row))
                continue
            seen.add(row)
            kept.append(dict(source=str(path), row=row, offset=offset))
            tapes.append(drive)
    captures = np.array([r['row'] for r in kept])
    assert len(captures) == len(set(public['episode'][captures]))
    enriched = public['paid'].copy()
    enriched[captures] = True
    assert np.all(~public['paid'][captures])
    # Identical selector as TT1156 on an updated public success table.
    bank = B.cover(public['key'], public['episode'], public['distance'] > history['radius'],
                   enriched, history['radius'], max(B.BUDGET), True)
    np.savez_compressed(LESSONS, rows=captures, drive=np.stack(tapes), active=bank)
    report = dict(pins=A.pins(files), lessons=A.digest(LESSONS), records=kept, duplicates=repeated,
                  n=len(captures), unusual=int(sum(public['distance'][captures]>history['radius'])),
                  retained={b:int(np.isin(bank[:b], captures).sum()) for b in B.BUDGET},
                  method='Historical signed and reissued successes on exact TT1155 faults '
                  'from TT875, TT922, TT938, TT953 and TT990. Keep the first successful '
                  'teacher per original approach in study order, with exact public +6 '
                  'ball reading. Drive uses the teacher encoder history at +6. Treat a '
                  'repaired approach as successful when recomputing TT1156 active cover. '
                  'Includes unequal prior teacher effort. No attribution to active '
                  'teacher query or to online learning.', cpu=process_time())
    A.write(SUMMARY, report)
    print(len(captures), report['unusual'], report['retained'], repeated, flush=True)


if __name__ == '__main__':
    build()
