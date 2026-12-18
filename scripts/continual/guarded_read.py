"""CL495. File-only, timestamped optical expiry at the actual actuator exchange."""
from pathlib import Path
import argparse
from collections import Counter
import json
from time import perf_counter_ns
import numpy as np
from . import image_queue as queue, deferred_read
from .image_queue import shadow, guard


def exchange(exposure, start):
    """Earliest even tick after the base delivery interval, rounded to ns."""
    target = exposure+shadow.DELAY-start
    tick = 2*((target*30)//shadow.NS)
    return tick+2*int(shadow.clock(tick)<target)


def delivery(rows,samples,start,ticks,costs=None):
    if costs is None:
        costs = [v[3] for v in samples]
    prior = ray = last = None
    pending = {}
    status = Counter()
    margins = []
    for row,item,end in zip(rows,samples,queue.timeline(rows,costs,True),strict=True):
        reason = shadow.vision.validate(row,last)
        if reason:
            raise ValueError(reason)
        last = row
        stamp = row['outside_ns']
        t = exchange(stamp,start)
        if stamp<start or t>=ticks:
            status['outside_record'] += 1
            continue
        if end>start+shadow.clock(t):
            prior = ray = None
            status['late'] += 1
            continue
        mono,pair,ray = queue.geometry(*item[:3],row,ray)
        pos = pair if pair is not None else mono
        if pos is None or not np.isfinite(pos).all():
            prior = None
            status['missing'] += 1
            continue
        status['both' if pair is not None else 'outside'] += 1
        if prior is not None:
            when,p = prior
            if 25_000_000<=stamp-when<=42_000_000:
                if t in pending:
                    raise ValueError('Two velocity packets for one write')
                pending[t] = (end,stamp,np.r_[pos,(pos-p)*(shadow.NS/(stamp-when))])
                margins.append((start+shadow.clock(t)-end)/1.e6)
        prior = stamp,pos
    return pending,dict(images=dict(status),minimum_slack_ms=min(margins,default=None))


def rehearse(data,pending,compare=None):
    start,ticks,readings = shadow.validate(queue.start.quantized(data))
    if any(t%2 or not 0<=t<ticks or not start<=stamp<=end<=start+shadow.clock(t)
           or exchange(stamp,start)!=t or np.shape(packet)!=(6,) or not np.isfinite(packet).all()
           for t,(end,stamp,packet) in pending.items()):
        raise ValueError('Invalid delivered observation')
    inputs = iter(sorted((end,stamp) for end,stamp,_ in pending.values()))
    reading = next(inputs,None)
    expiry = guard.Expiry(start)
    motor = deferred_read.Deferred(shadow.bus.Limited(shadow.snapshot.restore(slow=True),False).step)
    moves,elapsed = [],[]
    reason = stop = None
    for t in range(ticks):
        now = start+shadow.clock(t)
        while reading is not None and reading[0]<=now:
            if not expiry.check(*reading):
                break
            reading = next(inputs,None)
        if not expiry.check(now,None):
            reason = 'no_track' if expiry.last is None else 'expired'
            stop = t
            break
        if t%2==0:
            q = np.asarray(readings[t//2]['q'])
        x = pending[t][2] if t in pending else None
        before = perf_counter_ns()
        u = motor.step(x,q)
        elapsed.append((perf_counter_ns()-before)/1.e6)
        if not np.isfinite(u).all() or (u.any() and (t%2 or expiry.last is None)):
            raise ValueError('Invalid proposed movement')
        if compare is not None:
            compare(t,u)
        if u.any():
            moves.append(t)
    return dict(stop=stop,reason=reason,writes=len(moves),first_move=min(moves,default=None),
                last_move=max(moves,default=None),peak_motor_ms=max(elapsed,default=None))


def replay(root,rows,data):
    samples = queue.extract(root,rows)
    start,ticks,_ = shadow.validate(data)
    packets,report = delivery(rows,samples,start,ticks)
    return dict(report,**rehearse(data,packets))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    frames,control = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    print(json.dumps(replay(root,frames,control),allow_nan=False,indent=2))
