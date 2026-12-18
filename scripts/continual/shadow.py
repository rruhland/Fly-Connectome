"""Offline 60 Hz shadow motor for registered, timestamped two-view recordings.

There is no device connection or output of motor commands in the CLI.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
from time import perf_counter_ns
import numpy as np
from . import staggered_preflight as vision, issued_action as bus, snapshot_replay as snapshot

NS = 1_000_000_000
DELAY = 50_000_000


def clock(tick):
    return round(tick*NS/60)


def schedule(rows, reports, start, ticks):
    if len(rows)!=len(reports):
        raise ValueError('Mismatched camera records')
    slots = {}
    last = None
    issues = Counter()
    for row, result in zip(rows,reports,strict=True):
        reason = vision.validate(row,last)
        if reason is not None:
            raise ValueError(reason)
        last = row
        exposure = row['outside_ns']
        delta = exposure+DELAY-start
        t = (delta*60)//NS
        if clock(t)<delta:
            t += 1
        if exposure<start or t>=ticks:
            issues['outside_record'] += 1
            continue
        if t in slots:
            raise ValueError('Multiple observations in one control slot')
        status = result['status']
        if status not in ('outside','both'):
            issues[status] += 1
            slots[t] = (exposure,None)
            continue
        if row['ready_ns']>exposure+DELAY or not 0.<=result['age_ms']<=50.:
            raise ValueError('Late packet labeled available')
        pos = np.array(result[status],dtype=float)
        if pos.shape!=(3,) or not np.isfinite(pos).all():
            raise ValueError('Invalid triangulation')
        slots[t] = (exposure,pos)
    packets = {}
    previous = None
    for t,(stamp,p) in slots.items():
        if previous is not None and p is not None:
            a,q = previous
            if 25_000_000<=stamp-a<=42_000_000:
                packets[t] = np.r_[p,(p-q)*(NS/(stamp-a))]
        previous = None if p is None else (stamp,p)
    return packets,dict(issues)


def validate(data):
    start,ticks,readings = (data[k] for k in ('start_ns','ticks','encoders'))
    if type(start)!=int or start<0 or type(ticks)!=int or ticks<1 or len(readings)!=(ticks+1)//2:
        raise ValueError('Invalid control timeline')
    for i,r in enumerate(readings):
        q = np.asarray(r['q'],float)
        stamp = r['sample_ns']
        ready = r['ready_ns']
        tick = start+clock(i*2)
        if (type(stamp)!=int or type(ready)!=int or stamp<0 or stamp>ready or ready>tick or
                tick-stamp>17_000_000 or q.shape!=(5,) or not np.isfinite(q).all()):
            raise ValueError('Invalid or stale joint reading')
    return start,ticks,readings


def run(root, rows, data, **options):
    start,ticks,readings = validate(data)
    estimate = vision.replay(root,rows,**options)
    packets,issues = schedule(rows,estimate['frames'],start,ticks)
    actor = bus.Limited(snapshot.restore(slow=True),False)
    writes, times = [], []
    active = []
    for t in range(ticks):
        if not t%2:
            q = np.asarray(readings[t//2]['q'],float)
        begin = perf_counter_ns()
        u = actor.step(packets.get(t),q)
        times.append((perf_counter_ns()-begin)*1.e-6)
        if not np.isfinite(u).all() or (t%2 and np.any(u)):
            raise ValueError('Invalid shadow action')
        if not t%2 and u.any():
            active.append(t)
        writes.append(u)
    result = dict(ticks=ticks,images=estimate['counts'],rejected=issues,packets=len(packets),
                  movement=len(active),unsupported=sum(t>=6 and t-1 not in packets and t-2 not in packets
                                                     for t in active),
                  motor_ms=np.percentile(times,[50,95,99,100]).tolist(),
                  late_motor=sum(t>1000/60 for t in times))
    return result,np.stack(writes)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    rows,data = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    report,_ = run(root,rows,data)
    print(json.dumps(report,allow_nan=False,indent=2))
