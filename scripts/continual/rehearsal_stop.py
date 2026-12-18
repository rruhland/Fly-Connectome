"""CL490. File-only replay stops on stale vision. No hardware or command output."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import shadow

MAX_AGE = 100_000_000
STARTUP = 150_000_000


class Expiry:
    def __init__(self, start):
        self.first = start
        self.last = None
        self.stopped = False

    def check(self, tick_ns, exposure_ns):
        limit = self.first+STARTUP if self.last is None else self.last+MAX_AGE
        if tick_ns>=limit:
            self.stopped = True
        if not self.stopped and exposure_ns is not None:
            if (not self.first<=exposure_ns<=tick_ns or tick_ns-exposure_ns>=MAX_AGE or
                    (self.last is not None and exposure_ns<=self.last)):
                self.stopped = True
            else:
                self.last = exposure_ns
        return not self.stopped


def timed(rows, frames, start, ticks):
    packets,issues = shadow.schedule(rows,frames,start,ticks)
    times = {}
    for row in rows:
        exposure = row['outside_ns']
        target = exposure+shadow.DELAY-start
        t = (target*60)//shadow.NS
        t += int(shadow.clock(t)<target)
        if t in packets:
            times[t] = exposure
    assert times.keys()==packets.keys()
    return packets,times,issues


def rehearse(data, packets, times, compare=None):
    start,ticks,readings = shadow.validate(data)
    if packets.keys()!=times.keys():
        raise ValueError('Missing exposure')
    guard = Expiry(start)
    controller = shadow.bus.Limited(shadow.snapshot.restore(slow=True),False)
    gap = []
    movement = 0
    last_move = stopped = reason = None
    for t in range(ticks):
        now = start+shadow.clock(t)
        if not guard.check(now,times.get(t)):
            stopped,reason = t,'no_initial_track' if guard.last is None else 'expired'
            break
        if not t%2:
            q = np.asarray(readings[t//2]['q'],float)
        x = packets.get(t)
        if x is not None and (np.shape(x)!=(6,) or not np.isfinite(x).all()):
            raise ValueError('Invalid observation')
        u = controller.step(x,q)
        if not np.isfinite(u).all() or (t%2 and np.any(u)):
            raise ValueError('Invalid motor output')
        if u.any() and guard.last is None:
            stopped,reason = t,'motion_before_track'
            break
        if compare is not None:
            compare(t,u)
        if not t%2:
            gap.append(np.max(np.abs(controller.sent-controller.sample))/shadow.bus.pulses.PERIOD)
            if u.any():
                last_move = t
                movement += 1
    return dict(stop=stopped,reason=reason,writes=movement,last_move=last_move,
                maximum_tracking_counts=float(max(gap,default=0.)))


def replay(root, rows, data, **opts):
    start,ticks,_ = shadow.validate(data)
    estimated = shadow.vision.replay(root,rows,**opts)
    packets,times,issues = timed(rows,estimated['frames'],start,ticks)
    return dict(images=estimated['counts'],rejected=issues,**rehearse(data,packets,times))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    rows,data = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    print(json.dumps(replay(root,rows,data),allow_nan=False,indent=2))
