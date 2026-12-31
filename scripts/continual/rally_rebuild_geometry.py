"""CL1960. Relaxed radius in the learned body. Offline diagnosis only."""
from pathlib import Path
import json

import numpy as np

from .rally_rebuild_teacher import ROOT, META, SHIFT, cpu, pins, read
from .rally_rebuild_score import REPORT, PILOT, measured, branch

PLAN = ROOT/'DIAGNOSE.md'
LOCK = '8a03c04a888b4cdce39e76edb3d11fb5554c4c890ecebd25835e452d42b7e256'
OUT = ROOT/'geometry.json'
TRAJECTORIES = ROOT.parent/'cl1951_high_window/paths.json.gz'


def relaxed(arm, shift, xyz, lo, hi, shoulder_lo, shoulder_hi, count=81):
    """Distance to a ball when distal links are free to extend in the pan plane.

    The pan grid permits a lower bound at each sampled time by subtracting the
    maximum movement of the ball in the rotating frame across half a grid cell.
    """
    assert tuple(arm.sign) == (-1, -1)
    c = arm.coef[:, 0]
    xyz = xyz-c[:3]-shift
    p = np.linspace(lo, hi, count, axis=-1)
    width = (hi-lo)/(count-1)
    x, y, z = xyz.T[:, :, None]
    s, co = np.sin(p), np.cos(p)
    side = co*x-s*y-c[3]
    reach = s*x+co*y-c[4]
    angle = np.arctan2(c[6], c[5])
    target = angle-np.arctan2(z, reach)
    # The nearest arm angle is either aligned modulo 2π, or at an endpoint.
    span = (shoulder_hi-shoulder_lo)[:, None]
    delta = (target-shoulder_lo[:, None]) % (2*np.pi)
    gap = np.maximum(0., np.minimum(delta-span, 2*np.pi-delta))
    length = np.hypot(c[5], c[6])
    norm = np.hypot(z, reach)
    shortfall = np.sqrt((norm-length)**2+2*norm*length*(1.-np.cos(gap)))
    proximal = np.maximum(0., shortfall-np.hypot(c[7], c[8])-np.hypot(c[9], c[10]))
    residual = np.hypot(proximal, side)
    resolution = np.linalg.norm(xyz[:, :2], axis=1)*.5*width
    d = np.maximum(0., residual.min(axis=1)-resolution)
    # Remove the wrist's optical offsets in the depth and face plane separately.
    n = arm.coef[11:, 1]
    depth = abs(n@c[11:])+.026
    offset = abs(n[::-1]@(c[11:]*[1., -1.]))
    return np.maximum(0., np.sqrt(np.maximum(0., d*d-depth*depth))-offset)


def bounds(arm, shift, limits, home, m, path):
    direction = np.sign(m['f'][0])
    t = path[:, 0]*60.+m['t']-m['first']-3.
    lo, hi = limits[1:]
    result = {}
    for label, advance in (('free', None), ('visible', 0.), ('earlier', 20.)):
        pan = np.full_like(t, 4.) if advance is None else np.maximum(0., t-2.)*.044
        shoulder = np.full_like(t, 4.) if advance is None else np.maximum(0., t-2.+advance)*.028
        for side in ('rear', 'front'):
            positive = (direction > 0.) == (side == 'front')
            lower = np.maximum(0. if positive else lo[0], home[0]-pan)
            upper = np.minimum(hi[0] if positive else 0., home[0]+pan)
            assert (upper > lower).all()
            low = np.maximum(lo[1], home[1]-shoulder)
            high = np.minimum(hi[1], home[1]+shoulder)
            r = relaxed(arm, shift, path[:, 1:4], lower, upper, low, high)
            k = int(r.argmin())
            result[label+'_'+side] = dict(mm=1000.*r[k], y=path[k, 2], lead=t[k])
    return result


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not OUT.exists() and pins([PLAN])[str(PLAN)] == LOCK
    files = [PLAN, TRAJECTORIES, SHIFT, body.MODEL, body.__file__, __file__, META, REPORT]
    stock = read(TRAJECTORIES)
    arm = body.Arm()
    shift = np.load(SHIFT)['shift']
    limits = np.array(stock['limits'])
    home = np.array(json.loads(META.read_bytes())['start'])
    rows, summary = [], {}
    for panel, source in ((909, PILOT), (914, ROOT/'transfer_914.json.gz')):
        files.append(source)
        paired = {(r['m']['i'], r['m']['j']): r for r in read(source)['rows']}
        motion, errors = [], []
        for m in stock['rows']:
            if m['panel'] != panel:
                continue
            assert m['f'][1] > 1.20
            grades = [bounds(arm, shift, limits, home, m, np.asarray(path)) for path in m['tracks']]
            logged = paired.get((m['i'], m['j']))
            rows.append(dict(panel=panel, i=m['i'], j=m['j'], won=m['won'], bounds=grades))
            if not logged:
                continue
            for b in logged['branches']:
                q = measured(b)[m['first']+3-logged['start']:]
                if len(q) >= 11:
                    travel = abs(q[10:, :2]-q[0, :2])/(np.arange(10, len(q))[:, None]-2.)
                    motion.append(travel.max(0))
                if b['reason']:
                    continue
                for condition, g in zip(grades, b['grades'], strict=True):
                    if g['radius'] is not None:
                        minimum = min(condition['free_rear']['mm'], condition['free_front']['mm'])
                        errors.append(minimum-1000.*g['radius'])
        summary[panel] = dict(motions=len(motion), maxima=np.max(motion, axis=0).tolist(),
                              contacts=len(errors), max_excess_mm=max(errors))
        for won in (False, True):
            sample = [r for r in rows if r['panel'] == panel and r['won'] == won]
            stats = {}
            for label in sample[0]['bounds'][0]:
                r = np.array([[a[label]['mm'] for a in m['bounds']] for m in sample])
                stats[label] = dict(n=len(sample), median=np.median(r, axis=0).tolist(),
                                    over55=(r > 55).sum(0).tolist(), over65=(r > 65).sum(0).tolist())
            summary[panel]['wins' if won else 'faults'] = stats
        print(panel, summary[panel]['maxima'], summary[panel]['contacts'], summary[panel]['max_excess_mm'])
        print(summary[panel]['faults'])
    OUT.write_text(json.dumps(dict(rows=rows, summary=summary, pins=pins(files), cpu=cpu()), indent=2)+'\n')


if __name__ == '__main__':
    run()
