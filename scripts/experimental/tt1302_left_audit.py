"""Census of every earned approach in the TT1301 training fork."""
from collections import Counter
from pathlib import Path

from . import tt1275_fast_practice as metric, tt1301_left_practice as pilot
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1302_left_audit')


def qualifies(row):
    return bool(metric.fast_deep(row) and row['predicted_x'] is not None and row['predicted_x'] < -.20)


def summarize(rows):
    eligible = [r for r in rows if qualifies(r)]
    groups = dict(all=rows, fast_deep=[r for r in rows if metric.fast_deep(r)],
                  fast_deep_left=eligible, fast_deep_left_low=[r for r in eligible if metric.low(r)])
    return {k: dict(**metric.counts(v), touches=sum(r['touch'] is not None for r in v),
                    contact_left=sum(bool(r['touch'] and r['touch'][0] < -.20) for r in v),
                    public_fast_deep=sum(metric.public_fast_deep(r) for r in v)) for k, v in groups.items()}


def run():
    ROOT.mkdir(exist_ok=True)
    p = _read(pilot.PLAN)
    report = pilot.ROOT/'prior.json'
    manifest = _read(report)
    assert manifest['protocol'] == _hash(pilot.PLAN)
    assert p['indices'] == list(range(pilot.N))
    sources = [Path(m.__file__) for m in (pilot, pilot.S, metric, metric.archive, metric.archive.optics)]
    sources.extend([report, pilot.PLAN, Path(__file__)])
    rows = []
    state = p['start']
    for i, digest in zip(p['indices'], manifest['files'], strict=True):
        f = pilot.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f) == digest
        sources.append(f)
        g = _read(f)
        assert g['protocol'] == manifest['protocol'] and g['start'] == state
        assert g['complete'] and g['points'][-1]['reason'] == 'arm_fault'
        pilot.S.check_game(g)
        state = g['end']
        for j, pt in enumerate(g['points']):
            pl = pt['placements']
            assert len(pt['credit']) == len(pt['windows']) == len(pl['delivered'])
            for k in range(1, len(pt['credit'])):
                row = metric.approach(pt, f, j, k)
                q = pl['requested'][k]
                preview = q.get('preview') or {}
                rows.append(dict(row, index=i, target=q['target'], selected=q['selected_sector'],
                                 projected=bool(preview.get('extreme')), fast_deep_left=qualifies(row)))
    assert len(rows) == manifest['coverage']['answered']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources}
    out = dict(pins=pins, counts=summarize(rows), selection=dict(Counter(r['selected'] for r in rows)),
               projected=sum(r['projected'] for r in rows), arrivals=rows)
    _write(ROOT/'summary.json', out)
    print(out['counts'], out['selection'], out['projected'])


if __name__ == '__main__':
    run()
