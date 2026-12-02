"""Audit real rebound dynamics in physically overlapping receiver regions."""

from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from . import tt243_full_table as bench
from .tt244_fixed_stock_reach import StockReach
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt249_rebound_dynamics')
PRIOR = Path('artifacts/tt247_progressive_table')
PLANES = (-1.42, -1.50, -1.58)
GEOMETRIC_MATCH = .055
SOURCES = {
    'ordinary': bench.ROOT / 'reach.json.gz',
    'full': bench.ROOT / 'full.json.gz',
    'spatial_practice': PRIOR/'live.json.gz',
    'fresh_full': PRIOR/'prior.json.gz',
}


def crossing(path, p0, side):
    """Return the descending-y plane crossing, interpolated between last solver knots."""
    idx = np.flatnonzero(path[:, 2] <= side)
    if not len(idx):
        return None
    i = idx[0]
    right = path[i]
    left = path[i-1] if i else p0
    if left[2] < side or left[2] <= right[2]:
        return None
    w = (left[2] - side)/(left[2] - right[2])
    return left * (1 - w) + right * w


def event_between(events, start, end, collider):
    return next((e for e in events if start <= e['time'] <= end and e['kind'] == 'separation'
                 and e.get('collider') == collider), None)


def sample(flight, reach, card, row):
    deliveries = row['placements']['delivered']
    for i, offer in enumerate(deliveries):
        b = offer['near_bounce']
        touch = offer['near_contact']
        start = b['time']
        terminal = row['events'][-1]['time']
        end = touch['time'] if touch else terminal
        s = event_between(row['events'], start, end, 'table')
        far = event_between(row['events'], offer['far_contact']['time'], start, 'rival_racket')
        age = None if not s else s['time']-start
        doc = dict(id=card['id'], leg=i, paid=offer['near_landed'], touch=touch is not None,
                   target=offer['target'], bounce=b['location'], native_release_time_s=offer['far_contact']['time'],
                   separation_delay_s=age, exact_far_departure=None if far is None else [*far['velocity'],*far['spin']],
                   exact_table_separation=None if not s else [*s['ball'],*s['velocity'],*s['spin']],
                   cross={}, terminal=row['events'][-1].get('reason'))
        if s:
            path = flight.path(s['ball'], s['velocity'], s['spin'], 1, bounced=True, horizon=1.0)
            p0 = np.r_[0., s['ball'], s['velocity'], s['spin']]
            for plane in PLANES:
                x = crossing(path, p0, plane)
                if x is not None:
                    # The isolated native solver continues the exact true table exit state
                    # deliberately without the near blade or station. Those samples can
                    # match geometry but are labeled if censored in the actual point.
                    xyz = x[1:4][None,:]
                    gap = float(max(reach.generous_gap(xyz)[0], reach.swept_gap(xyz)[0]))
                    t = float(x[0] + s['time'])
                    doc['cross'][str(plane)] = dict(state=x[1:].tolist(), time_from_far_contact_s=t-offer['far_contact']['time'],
                        time_from_bounce_s=t-start, censored=t>end+1e-7, outer_gap_m=gap)
        yield doc


def stats(d, field):
    if not len(d):
        return None
    return dict(keys=field, levels=[.10,.25,.50,.75,.90], quantiles=np.quantile(d,[.10,.25,.50,.75,.90],axis=0).tolist())


def summarize(rows, ordinary=None):
    n = len(rows)
    out = dict(all_offers=n, first_offers=sum(x['leg']==0 for x in rows), paid=sum(x['paid'] for x in rows),
               table_spins=stats([x['exact_table_separation'][6:] for x in rows if x['exact_table_separation']],
                                 ['spin_x','spin_y','spin_z']), planes={})
    for plane in map(str,PLANES):
        hits = [r for r in rows if plane in r['cross'] and not r['cross'][plane]['censored']]
        within = [r for r in hits if r['cross'][plane]['outer_gap_m']<=0.]
        states = [r['cross'][plane] for r in within]
        report=dict(crossed=len(hits), within_outer=len(within), paid=sum(r['paid'] for r in within),
                    post_bounce=stats([np.r_[v['state'], v['time_from_bounce_s'], v['time_from_far_contact_s']] for v in states],
                                      ['x','y','z','vx','vy','vz','spin_x','spin_y','spin_z','bounce_age','far_contact_age']))
        if ordinary is not None:
            donors = [r for r in ordinary if r['paid'] and plane in r['cross'] and not r['cross'][plane]['censored']]
            table = np.array([r['cross'][plane]['state'] for r in donors])
            pairs=[]
            for row in within:
                x=np.array(row['cross'][plane]['state'])
                diff=np.linalg.norm(table[:,[0,2]]-x[[0,2]],axis=1)
                close=np.where(diff<=GEOMETRIC_MATCH)[0]
                pair=dict(id=row['id'],leg=row['leg'],paid=row['paid'], xz_m=x[[0,2]].tolist(),
                          donor_count=len(close), nearest_xz_gap_m=float(diff.min()))
                if len(close):
                    differences=x[3:]-table[close,3:]
                    ages=row['cross'][plane]['time_from_bounce_s']-np.asarray([donors[i]['cross'][plane]['time_from_bounce_s'] for i in close])
                    flight_age=row['cross'][plane]['time_from_far_contact_s']-np.asarray([donors[i]['cross'][plane]['time_from_far_contact_s'] for i in close])
                    nearest=diff.argmin()
                    pair.update(closest=dict(id=donors[nearest]['id'],leg=donors[nearest]['leg']),
                                signed_delta_median=np.median(np.c_[differences,ages,flight_age],axis=0).tolist())
                pairs.append(pair)
            report['matched_paid_ordinary_geometry']=pairs
            report['paired_signed_medians']=stats([p['signed_delta_median'] for p in pairs if p['donor_count']],
                                                  ['vx','vy','vz','spin_x','spin_y','spin_z','bounce_age','far_contact_age'])
        out['planes'][plane]=report
    return out


def inspect():
    start = process_time()
    p = _read(bench.PLAN)
    pts = {}
    with bench.centered(p['ready']), closing(bench.full.arena()) as a:
        reach = StockReach(a.model)
        for name, file in SOURCES.items():
            d = _read(file)
            if len(d['cards']) != len(d['rows']) or d['ready'] != p['ready']:
                raise ValueError('Requires complete source tapes from the identical fixed center body')
            pts[name] = [e for card, row in zip(d['cards'], d['rows'], strict=True)
                         for e in sample(a.partner.flight, reach, card, row)]
    result = {n: summarize(data, None if n=='ordinary' else pts['ordinary']) for n,data in pts.items()}
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'dynamics.json', dict(inputs={str(p):_hash(p) for p in SOURCES.values()},
           match_xz_radius_m=GEOMETRIC_MATCH, receipt_cpu_s=process_time()-start,
           rule='Compare actual native table exits and uncensored receiver-plane crossings. Isolated airborne continuation is initialized only from actual native table separation and is comparison-only. Censored crossings cannot define achieved reach. Outermost stroke envelope deliberately ignores effort, angle limits and collisions. Nearest matched geometric neighborhoods are observational, not causal spin estimates.',
           results=result, offers=pts))
    for n,r in result.items():
        print(n, r['all_offers'], r['paid'],[(depth,p['crossed'],p['within_outer']) for depth,p in r['planes'].items()],flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('inspect',))
    ap.parse_args()
    inspect()
