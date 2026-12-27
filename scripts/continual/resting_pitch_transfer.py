"""CL1724. Exploratory wrist-indexed retrieval on independently moving cameras and grips."""
import argparse
import gzip
import hashlib
import json
from math import dist
from pathlib import Path
from statistics import mean, median

from . import resting_grip, resting_pitch
from .resting_pitch_score import ROOT

OUT = ROOT/'transfer.json.gz'
PANELS = {'moving':'cl1148_roll_grip', 'repeat':'cl1412_steady_grip/repeat/local',
          'fresh':'cl1412_steady_grip/fresh/local', 'fixed':'cl1414_fixed_handle/posterior/local'}


def retrieve(items, key, fallback):
    values = [value for wrist, value in items if wrist and key
              and abs(key[0]-wrist[0]) <= .02 and dist(key[2:4], wrist[2:4]) <= 3.]
    return (median(values), len(values)) if values else (fallback, 0)


def history(name, rows, g):
    memory = resting_grip.Grip()
    ledger, references, seen = [], [], []
    for j, r in enumerate(rows):
        fallback, key = r['cue']['estimate'], r['x']['wrist']
        kept, n = retrieve(ledger, key, fallback)
        latest, _ = retrieve(ledger[-1:], key, fallback)
        estimates = dict(prior=fallback, grip=memory.before_ready(fallback), keyed=kept,
                         last=latest)
        # Post-Ready comparison. All others had only prior lessons and current wrist.
        enc = r['prefix']['prep'][-1]['encoder'][1:4]
        leveling = r['leveling']
        raw = leveling['raw']
        estimates['gravity'] = (raw['angle']-median(references)-sum(enc)
                                if references and raw else fallback)
        value = memory.finish(r['detections'], leveling, enc)
        if value is not None:
            ledger.append((key, value))
            references.append(raw['angle']-sum(enc)-value)
        angle = r['angle']
        changed = bool(seen and angle != seen[-1])
        yield dict(seed=r['seed'], group=g, panel=name, index=j, estimate=estimates,
                   lesson=value, n=n, actual=angle, changed=changed,
                   returned=changed and angle in seen, camera=name=='moving' and j in (2, 6))
        seen.append(angle)


def summary(rows):
    def stats(k):
        errors = [abs(r['estimate'][k]-r['actual']) for r in rows]
        return dict(n=len(rows), mae=mean(errors), worst=max(errors),
                    sign=sum(r['estimate'][k]*r['actual'] > 0 for r in rows),
                    within=sum(e <= 1 for e in errors))
    return {k:stats(k) for k in rows[0]['estimate']}


def run():
    files = {Path(__file__), Path(resting_grip.__file__), Path(resting_pitch.__file__),
             ROOT/'TRANSFER.md'}
    data = {}
    for name, folder in PANELS.items():
        traces = data[name] = []
        for g in range(4):
            path = ROOT.parent / f'{folder}/part-{g}.json.gz'
            files.add(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            if name == 'moving':
                rows = [r for r in rows if r['role']=='blade']
            assert len(rows)==9 and rows[-1]['level'] is None
            traces.extend(history(name, rows, g))
    all_later = [r for panel in data.values() for r in panel if 0 < r['index'] < 8]
    sections = {name:[r for r in all_later if r['panel']==name] for name in PANELS}
    sections.update({k:[r for r in all_later if r[k]] for k in ('changed','returned','camera')})
    sections.update(steady=[r for r in all_later if not r['changed']],
                    new=[r for r in all_later if r['changed'] and not r['returned']])
    stats = {k:summary(rows) for k, rows in sections.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}
    return dict(pins=pins, rows=data, stats=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    data = run()
    blob = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if parser.parse_args().record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Transfer differs")
    for k, v in data['stats'].items():
        print(k, v['prior']['n'], [(name, round(s['mae'], 3), s['sign'], s['within'])
                                   for name, s in v.items()])


if __name__ == '__main__':
    main()
