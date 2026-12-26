"""CL1510. Offline impact accounting. No controller or training."""
from contextlib import nullcontext
import gzip
import json
from statistics import median
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def tangent(n):
    y = np.array([0., 1., 0.])
    t = y - n[1]*n
    return t / np.linalg.norm(t)


def compare(a, b):
    """Grade-only. Ideal rolling between successive contacts in a vertical plane."""
    ta, tb = tangent(a.normal), tangent(b.normal)
    du = .4*(b.surface @ tb - a.surface @ ta)*tb[1]
    turn = -.4*(b.incoming @ tb - a.outgoing @ ta)*tb[1]
    true = b.outgoing[1] - b.incoming[1] - b.normal_y
    return dict(normal=b.normal_y, tangent=true, flat=du, pitch=turn,
                residual=true-du-turn, prior=-.4*(a.surface @ ta)*tb[1],
                slip=a.slip, current_slip=b.slip)


def replay(job, group):
    """Reissue the archived commands only. Inspect the unchanged simulator impulse."""
    from . import early_control as ec, sliding_drop as sd
    check_output, slide = subprocess.check_output, sd.slide
    records = []

    def dispatch(args, **kwargs):
        if args == ['node', ec.SCRIPT]:
            args = ['node', '-r', './scripts/continual/fast_impact.cjs', ec.SCRIPT]
        return check_output(args, **kwargs)

    def unchanged(r, _):
        before = r['warm'] + r['idle'] + r['prefix']['prep']
        return dict(cuts=[]), dict(commands=[t['issued'] for t in r['trace']],
                                  origin=r['prefix']['origin'], edits=[],
                                  before=[t['issued'] for t in before])

    def observe(v, w, n, surface, normal_impulse, mu):
        out, spin = slide(v, w, n, surface, normal_impulse, mu)
        rel = out + np.cross(spin, -sd.RADIUS*n) - surface
        records.append(SimpleNamespace(normal=n.copy(), surface=surface.copy(),
            incoming=v-normal_impulse*n, outgoing=out.copy(), normal_y=n[1]*normal_impulse,
            slip=float(np.linalg.norm(rel - (rel @ n)*n))))
        return out, spin

    with job.condition(group, 'online') as run:
        rows = json.loads(gzip.decompress(job.path(group, 'online').read_bytes()))[:-1]
        adapter = SimpleNamespace(setup=lambda _: nullcontext(),
                                  offers=lambda g: list(run.play.offers(g))[:-1])
        with (patch.multiple(ec, run=adapter, design=unchanged),
              patch.object(subprocess, 'check_output', dispatch), patch.object(sd, 'slide', observe)):
            ec.build(group, rows, [None]*len(rows))
    output = []
    for r in rows:
        count = len(r['contacts'])
        hits, records = records[:count], records[count:]
        for hit, label in zip(hits, r['contacts'], strict=True):
            np.testing.assert_allclose(hit.outgoing, label['outgoing'], rtol=0, atol=1e-12)
        output.append((r, hits))
    assert not records
    return output


def optical(observations):
    """Public proxy at each observed reversal. Input times follow the CL1502 clocks."""
    faces, output = [], []
    falling = False
    low = None
    for obs in observations:
        faces.extend((time, mark) for time, mark in obs['frames'] if mark and mark[2] > 0)
        for sample in obs['samples']:
            if not sample:
                continue
            if sample['vz'] < -.28:
                falling = True
            if not falling:
                continue
            if low is None or sample['z'] < low['z']:
                low = sample
            if sample['vz'] <= .28:
                continue
            when = low['t']-.5
            left = [p for p in faces if 0 < when-p[0] <= .065]
            right = [p for p in faces if 0 < p[0]-when <= .065]
            speed = None
            if left and right:
                t, a = left[-1]
                u, b = right[0]
                if .030 <= u-t <= .100:
                    speed = .152*(b[0]-a[0])/((u-t)*(a[2]+b[2]))
            output.append((obs['now'], speed))
            falling, low = False, None
    return output


def available(rows, index):
    """Associate by order. True timing and surface velocity are scoring targets only."""
    errors, baseline = [], []
    for r, hits in rows:
        cues = optical(t['obs'] for t in r['trace'] if t['started'] and not t['stopped'])
        if len(hits) <= index or len(cues) < index:
            continue
        now, estimate = cues[index-1]
        if estimate is None or now > r['contacts'][index]['time']-2/30:
            continue
        value = compare(hits[index-1], hits[index])['prior']
        errors.append(abs(value+.4*estimate))
        baseline.append(abs(value))
    return len(errors), [round(1000*np.mean(x), 2) if x else None for x in (errors, baseline)]


def summarize(rows):
    for index in (1, 2):
        values = [compare(h[index-1], h[index]) for _, h in rows if len(h) > index]
        if not values:
            continue
        print('contact', index+1, 'count', len(values), 'of', len(rows))
        print('early public cues and MAE mm/s vs zero', available(rows, index))
        print('slip before / after', *(sum(x[k] > 1e-8 for x in values)
                                        for k in ('slip', 'current_slip')))
        print('median absolute mm/s', {k: round(1000*median(abs(x[k]) for x in values), 2)
                                       for k in ('normal', 'tangent', 'flat', 'pitch', 'prior', 'residual')})
        print('MAE mm/s, no tangential / flat / pitch only / combined / prior speed zero',
              *(round(1000*np.mean([abs(x['tangent']-f(x)) for x in values]), 2)
                for f in (lambda x: 0, lambda x: x['flat'], lambda x: x['pitch'],
                          lambda x: x['pitch']+x['flat'], lambda x: x['pitch']+x['flat']-x['prior'])))
    for r, hits in rows:
        if r['seed'] == 150202 and len(hits) > 1:
            print('150202', compare(*hits[:2]))


def main():
    from . import release_learning as job, release_learning_inward as inward
    import resource
    for key, context in [('CL1502', nullcontext()), ('CL1508', inward.inward())]:
        with context:
            rows = [row for g in range(4) for row in replay(job, g)]
            print(key, 'contacts', sum(len(h) for _, h in rows), flush=True)
            summarize(rows)
    print('CPU seconds', sum(u.ru_utime+u.ru_stime for u in
                             map(resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))))


if __name__ == '__main__':
    main()
