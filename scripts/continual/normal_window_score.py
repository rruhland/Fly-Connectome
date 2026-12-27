"""CL1672. Paired timing, landing and angular summaries by target and history."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from .normal_window import ROOT, cpu_time, pins


def read(name):
    x = json.loads(gzip.decompress((ROOT/name).read_bytes()))
    assert pins(map(Path, x['pins'])) == x['pins']
    return x['rows']


def radius(n, original):
    """Number of consecutive symmetric timing steps retaining the original streak."""
    a = n[:, :, 18:] >= original[:, None, None, None]
    b = n[:, :, 18::-1] >= original[:, None, None, None]
    return np.cumprod(a & b, axis=2).sum(axis=2)-1


def compare(h, original):
    n = h[:, 0, 18]
    floor = h[:, 0].min(1)
    return dict(nominal=n.sum(0).tolist(), worst=floor.sum(0).tolist(),
                new=np.maximum(0, n-original[:, None]).sum(0).tolist(),
                lost=np.maximum(0, original[:, None]-n).sum(0).tolist(),
                preserve=(floor >= original[:, None]).sum(0).tolist(),
                tolerance=radius(h, original)[:, 0].mean(0).round(2).tolist(),
                worstArms=h[:, :6].min((1, 2)).sum(0).tolist(),
                pooled=h[:, 0].sum((0, 1)).tolist(),
                total=h.sum((0, 1, 2)).tolist())


def rank(a):
    return [int((a > 0).sum()), int((a == 0).sum()), int((a < 0).sum())]


def held(rows, worlds):
    def get(key):
        return np.array([r[key] for r in rows])[:, worlds]
    n = get('hits')
    active, crossed, same = get('active'), get('crossed'), get('same')
    # Use all cells for the power counts. Matched physical comparisons require
    # identical preceding launch and valid target for both variants.
    common = active[..., 1:].all(-1) & same
    paired = common & common[:, :, 18:19]
    present = paired & crossed[..., 1:].all(-1)
    shifted = np.arange(37) != 18
    offcenter = present & shifted
    clearance = get('clearance')
    def mean(x, keep):
        if not keep.any():
            return None
        return x[keep].mean(0).round(4).tolist()
    def totals(x):
        return x.sum((0, 1, 2)).tolist()
    return dict(all=int(common.size), same=int(same.sum()), common=int(common.sum()),
                active=totals(active), crossing=totals(crossed),
                inside=totals(crossed & (clearance >= 0)), pooled=totals(n),
                behind=totals(n[:, :, :18]), ahead=totals(n[:, :, 19:]),
                perHistory=rank((n[..., 1]-n[..., 2]).mean((1, 2))),
                angle=mean(get('angle'), paired & shifted), rate=mean(get('rate'), paired & shifted),
                drift=mean(get('drift'), paired & shifted),
                pairedLanding=int(offcenter.sum()), clearance=mean(clearance, offcenter),
                clearanceZero=mean(clearance, present & ~shifted),
                lift=mean(get('lift'), paired & shifted), rise=mean(get('rise'), paired & shifted),
                powerSame=totals(n*same[..., None]))


def tabulate(pairs):
    choices, cases = zip(*pairs, strict=True)
    speed = np.array([a['speed'] for a in choices])
    admitted = speed[:, 4]-speed[:, 3] >= 5.
    rows = [r for r, ok in zip(cases, admitted) if ok]
    actions = [a for a, ok in zip(choices, admitted) if ok]
    def median(x):
        return np.round(np.median(x, axis=0), 4).tolist()
    metrics = dict(total=len(cases), qualified=len(rows), speed=median(speed), still=int((speed[:, 1] <= 5).sum()))
    if not rows:
        return metrics
    h = np.array([x['hits'] for x in rows])
    o = np.array([x['score'] for x in rows])
    at = np.array([x['at'] for x in actions])[:, [0, 3, 4]]
    facts = np.array([x['target'] for x in actions])[:, [0, 3, 4]]
    costs = np.array([x['cost'] for x in actions])[:, [0, 3, 4]]
    metrics.update(speedAccepted=median(speed[admitted]), rigid=median(at[..., 5]*1000),
                   flexibility=median((at[..., 6]-at[..., 5])*1000), lift=median(facts[..., 0]*1000),
                   cost=median(costs), relative=compare(h, o),
                   native=held(rows, [0]), stress=held(rows, slice(0, 6)),
                   byGroup=[h[[x['group']==g for x in rows], 0].sum((0, 1)).tolist() for g in range(4)])
    if h.shape[1] > 6:
        metrics['lowGain'] = held(rows, [6])
        metrics['highGain'] = held(rows, [7])
    if 'motion' in rows[0]:
        moves = [x['motion'] for x in rows]
        metrics.update(measuredRapid=np.sum([[m['measured']['rapid'] for m in x] for x in moves], 0).tolist(),
                       issuedRapid=np.sum([[m['issued']['rapid'] for m in x] for x in moves], 0).tolist(),
                       measuredSpeed=median([[m['measured']['speed'] for m in x] for x in moves]),
                       jerk=median([[m['measured']['jerk_per_speed'] for m in x] for x in moves]))
    return metrics


def main(tight):
    names = ['tight.json.gz', 'tight_audit.json.gz'] if tight else ['choices.json.gz', 'audit.json.gz']
    a, b = map(read, names)
    rows = list(zip(a, b, strict=True))
    assert all((x['mode'], x['seed'], x['i']) == (y['mode'], y['seed'], y['i']) for x, y in rows)
    out = {}
    for mode in ('flex', 'carrier'):
        for i in range(3):
            table = tabulate([(x, y) for x, y in rows if x['mode'] == mode and x['i'] == i])
            out[f'{mode}{i+1}'] = table
            print(mode, i+1, table['qualified'], table['speed'], table['relative'], flush=True)
    files = [ROOT/x for x in names]+[Path(__file__)]
    with (ROOT/('summary_tight.json' if tight else 'summary.json')).open('x') as f:
        json.dump(dict(tables=out, pins=pins(files), cpu=cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main('tight' in sys.argv)
