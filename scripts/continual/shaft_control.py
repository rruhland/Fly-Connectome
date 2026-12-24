"""CL749. Closed-loop use of the CL748 side view on full-length drops."""
from pathlib import Path
import sys
from time import process_time

from . import (first_flight as motion, first_repeat as prior, long_offer,
               exposure_play as play, shaft_view)

ROOT=Path('artifacts/cl749_shaft_control')
ROLES=('original','drift','center')


def conditions(n):
    return dict(seed=74901+n,flex=bool(n%2),mode='slow' if (n//2)%2 else 'roll',
                swap=bool((n//4)%2),sign=prior.SIGNS[n%3])


def offer(key,role,model,engine):
    marks=[]
    drift=motion.OpticalDrift()
    observer=shaft_view.Shaft()

    class Observe(motion.Identity):
        def observe(self,row,wrist,now):
            gate=super().observe(row,wrist,now)
            d=dict(gate=gate,ball=row['ball'],face=row['face'],wrist=wrist)
            drift.observe(d)
            marks.append(d)
            return gate

    step=prior.exchange(engine,key['sign'],key['swap'])
    index=-15

    def actor(name,sample):
        nonlocal index
        for mark,p in zip(marks,sample['samples'],strict=True):
            observer.observe(mark,p)
        sample.update(now=index/30,frames=[[m['gate']['stamp'],m['face']] for m in marks],
                      drift=motion.state(drift),shaft=observer.read(index/30))
        marks.clear()
        index+=1
        out=step(name,sample)
        drift.read(out)
        return out
    row=long_offer.long_trial()(key['seed'],role,key['mode'],key['flex'],model,actor,
                                gate_type=Observe,frequency=1.27 if key['swap'] else 1.)
    return dict(row,**key,role=role)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with play.engine('shaft_control') as engine:
        for n in range(i,16,4):
            key=conditions(n)
            for role in ROLES:
                row=offer(key,role,model,engine)
                data.append(row)
                print(key['seed'],role,row['end'],len(row['contacts']),flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
