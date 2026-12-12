"""Compare TT1250 and TT1260 on 12 matched archived first earned returns."""
from collections import Counter
from pathlib import Path
from time import process_time

from . import tt1226_height_probe as probe, tt1260_low_deep as partner
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1261_low_deep_probe')
N = 12
replay = probe.replay


def sectors(proofs, touch):
    positions = [w['state'][1:4] for w in proofs]
    if touch:
        positions.append(touch['ball'])
    return [g for g in ('low', 'deep') if any(partner.covers(g, xyz) for xyz in positions)]


def summary(rows):
    report = replay.summary(rows)
    del report['baseline']
    groups = {}
    for group in ('low', 'deep'):
        asked = [r for r in rows if r['requested'] == group]
        groups[group] = dict(requested=len(asked), preview=sum(r['projected'] for r in asked),
            matched=sum(group in r['sectors'] for r in asked),
            observed=sum(group in r['sectors'] for r in rows))
    return dict(**report, groups=groups, selected=dict(Counter(r['requested'] for r in rows)),
                touches=sum(bool(r.get('contact')) for r in rows))


def run(a):
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    files, cases = replay.inputs()
    old = replay.ROOT/'replies.json.gz'
    if _hash(old) != _read(replay.ROOT/'summary.json')['replies']:
        raise ValueError('Changed historical tapes')
    cases = cases[:N]
    earlier = _read(old)[:N]
    pins = {f:files[f] for f, _, _ in cases}
    pins[str(old)] = _hash(old)
    for module in (probe, replay, partner, partner.pressure, partner.wings,
                   partner.wings.guard, partner.switch, partner.pressure.fast):
        path = Path(module.__file__).resolve().relative_to(Path.cwd())
        pins[str(path)] = _hash(path)
    rows = {}
    for label, context in [('pressure', partner.pressure.enabled), ('low_deep', partner.enabled)]:
        with context(a):
            current = []
            for (source, idx, pt), archived in zip(cases, earlier, strict=True):
                row = dict(source=source, point_index=idx, **probe.measure(a, pt))
                if any(row[k] != archived[k] for k in ('source', 'id', 'point_index', 'steps', 'prefix')):
                    raise ValueError('Changed paid arm return')
                for key in ('special', 'expanded', 'full_search', 'deep'):
                    row.pop(key, None)
                group = partner.kind(row['request']['target']) if label == 'low_deep' else 'pressure'
                row.update(requested=group, sectors=sectors(row.get('proofs', []), row.get('contact')))
                current.append(row)
            rows[label] = current
            print(label, summary(current), round(process_time()-start, 2), flush=True)
    path = ROOT/'pairs.json.gz'
    _write(path, dict(pins=pins, rows=rows))
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), pairs=_hash(path),
           results={k:summary(v) for k, v in rows.items()}))


if __name__ == '__main__':
    G = replay.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), replay.native.court(ready) as (court, _),
          replay.trial.course(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
