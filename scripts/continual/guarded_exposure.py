"""CL519. Disconnected replay. Only aggregate timing and action counts leave the CLI."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import guarded_read as original
from .guarded_read import queue,guard,shadow,deferred_read


def exposure_tick(stamp,start):
    # Match a regular simulation grid to within the rounding of an integer ns.
    t = (stamp-start)*60/shadow.NS
    return round(t) if shadow.clock(round(t))==stamp-start else t


class Stamped:
    def __init__(self,flight,start,pending):
        self.flight,self.start,self.pending = flight,start,pending

    def update(self,tick,x,plane):
        if x is None:
            return None
        # Deferred consumes a packet at its odd internal tick on the even write.
        if tick%2!=1 or tick+1 not in self.pending:
            raise ValueError('Missing exposure timestamp')
        _,stamp,_ = self.pending[tick+1]
        return self.flight.update(exposure_tick(stamp,self.start),x,plane)


def rehearse(data,pending,compare=None):
    start,ticks,readings = shadow.validate(queue.start.quantized(data))
    for t,(end,stamp,x) in pending.items():
        if (type(t)!=int or type(stamp)!=int or t%2 or not 0<=t<ticks or
                not start<=stamp<=end<=start+shadow.clock(t) or original.exchange(stamp,start)!=t
                or np.shape(x)!=(6,) or not np.isfinite(x).all()):
            raise ValueError('Invalid observation or timing')
    deliveries = iter(sorted((end,stamp) for end,stamp,_ in pending.values()))
    reading = next(deliveries,None)
    expire = guard.Expiry(start)
    instance = shadow.snapshot.restore(slow=True)
    instance.player.flight = Stamped(instance.player.flight,start,pending)
    motor = deferred_read.Deferred(shadow.bus.Limited(instance,False).step)
    moves,elapsed = [],[]
    reason = stop = None
    for t in range(ticks):
        now = start+shadow.clock(t)
        while reading is not None and reading[0]<=now:
            if not expire.check(*reading):
                break
            reading = next(deliveries,None)
        if not expire.check(now,None):
            reason = 'no_track' if expire.last is None else 'expired'
            stop = t
            break
        if t%2==0:
            q = np.asarray(readings[t//2]['q'])
        x = pending[t][2] if t in pending else None
        before = perf_counter_ns()
        u = motor.step(x,q)
        elapsed.append((perf_counter_ns()-before)/1.e6)
        if not np.isfinite(u).all() or (u.any() and (t%2 or expire.last is None)):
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
    packets,report = original.delivery(rows,samples,start,ticks)
    return dict(report,**rehearse(data,packets))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    frames,control = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    print(json.dumps(replay(root,frames,control),allow_nan=False,indent=2))
