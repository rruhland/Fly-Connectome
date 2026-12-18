"""CL551. Disconnected replay requiring timely arrival and timely use of vision."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import json
import numpy as np
from . import guarded_exposure as dated, compact_guard
from .guarded_exposure import original,shadow,queue,guard,deferred_read


def slack(deadline,encoder_ready,packet_ready,work,bus):
    if any(type(v)!=int or v<0 for v in (deadline,encoder_ready,packet_ready,work,bus)):
        raise ValueError('Expected nonnegative integer nanoseconds')
    return deadline-max(encoder_ready,packet_ready)-work-bus


def check(data,pending,bus_ns,*,cost=None,compare=None):
    """In memory only. Stop on the first unavailable or stale proposal."""
    start,ticks,readings = shadow.validate(queue.start.quantized(data))
    for t,(end,stamp,x) in pending.items():
        if (type(t)!=int or type(stamp)!=int or type(end)!=int or t%2 or not 0<=t<ticks or
                not start<=stamp<=end<=start+shadow.clock(t) or original.exchange(stamp,start)!=t
                or np.shape(x)!=(6,) or not np.isfinite(x).all()):
            raise ValueError('Invalid observation or timing')
    if type(bus_ns)!=int or bus_ns<0:
        raise ValueError('Supply communication budget in nanoseconds')
    deliveries = iter(sorted((end,stamp) for end,stamp,_ in pending.values()))
    reading = next(deliveries,None)
    expiry = guard.Expiry(start)
    consumed = None
    with compact_guard.install():
        instance = shadow.snapshot.restore(slow=True)
    instance.player.flight = dated.Stamped(instance.player.flight,start,pending)
    motor = deferred_read.Deferred(shadow.bus.Limited(instance,False).step)
    reason = stop = None
    moves,headroom,spent = [],[],[]
    for t in range(ticks):
        deadline = start+shadow.clock(t)
        while reading is not None and reading[0]<=deadline:
            if not expiry.check(*reading):
                break
            reading = next(deliveries,None)
        if not expiry.check(deadline,None):
            reason = 'expired' if expiry.last is not None else 'no_track'
            stop = t
            break
        before = perf_counter_ns()
        if t%2==0:
            # A completed packet for a future exchange cannot justify this write.
            if t in pending:
                consumed = pending[t][1]
            if consumed is not None and deadline-consumed>=guard.MAX_AGE:
                reason,stop = 'stale_at_use',t
                break
            if consumed is None and deadline-start>=guard.STARTUP:
                reason,stop = 'unused_track',t
                break
            encoder = readings[t//2]
            q = np.asarray(encoder['q'])
        x = pending[t][2] if t in pending else None
        u = motor.step(x,q)
        elapsed = perf_counter_ns()-before
        if not np.isfinite(u).all() or (u.any() and (t%2 or consumed is None)):
            raise ValueError('Invalid movement proposal')
        if t and t%2==0:
            available = pending[t][0] if t in pending else 0
            compute,bus = (elapsed,bus_ns) if cost is None else cost(t)
            margin = slack(deadline,encoder['ready_ns'],available,compute,bus)
            headroom.append(margin)
            spent.append(compute)
            if margin<0:
                reason,stop = 'deadline',t
                break
        if compare is not None:
            compare(t,u)
        if u.any():
            moves.append(t)
    return dict(stop=stop,reason=reason,moves=len(moves),first=min(moves,default=None),
                last=max(moves,default=None),slack_ns=min(headroom,default=None),peak_ns=max(spent,default=None))


def replay(root,rows,data,bus_ns):
    start,ticks,_ = shadow.validate(data)
    samples = queue.extract(root,rows)
    packets,report = original.delivery(rows,samples,start,ticks)
    return dict(report,**check(data,packets,bus_ns))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--bus-ns',type=int,required=True)
    args = cli.parse_args()
    frames,control = [json.loads((args.folder/f'{name}.json').read_text()) for name in ('frames','control')]
    print(json.dumps(replay(args.folder,frames,control,args.bus_ns),allow_nan=False,indent=2))
