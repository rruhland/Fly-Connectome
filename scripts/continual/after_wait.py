"""CL1016. Reenter after a missed start with three counterfactual memories."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import quiet_flight as quiet, variable_setup as fresh, recalled_lesson as branch
from .recalled_lesson import source,sim,job,play,trial

ROOT = Path('artifacts/cl1016_after_wait')
ROLES = ('measured','skip','predicted')


def path(slot):
    return ROOT/f'part-{slot}.json.gz'


def offers(slot):
    n = 0
    for panel in (source,fresh):
        for g in range(4):
            rows = [r for r in sim.play.read(panel.path(g)) if r['role']=='nearest']
            for j,(r,item) in enumerate(zip(rows,panel.offers(g),strict=True)):
                if r['level'] is None or any(d['gate']['verified'] for d in r['detections']):
                    continue
                n += 1
                if (n-1)%4!=slot:
                    continue
                (key,_,angle,_),place,wrist,offset = item
                for k in range(3):
                    p = ((place[0]+1+n%3)%4,6800+n) if k else place
                    level = None if k==2 else (.74,.83)[n%2]
                    spec = dict(key,seed=101601+3*(n-1)+k),level,angle,j+1
                    yield g,rows[:j+1],(spec,p,wrist,offset),k
    assert n==13


def memory(history,role):
    m = source.Memory('nearest')
    slope = json.loads(play.PRIOR.read_text())['slope']
    for i,r in enumerate(history):
        lesson,origin = r['lesson'],r['prefix']['origin']
        if i==len(history)-1:
            extra = quiet.passive(r['detections'],[t['issued'] for t in r['trace']],origin,slope)
            if extra and role=='measured':
                lesson = extra
            if extra and role=='predicted':
                lesson = dict(adjusted=r['estimate']+sum(origin))
        m.update(r['x'],m.read(r['x']),lesson,origin)
    return m


@contextmanager
def resume(engine,g,item,history,learner):
    marker = object()
    transfer = play.transfer
    steps = []
    old = [t for a in history for t in branch.chain(a)]
    def restore(header,sample):
        if header and header.get('pause'):
            out = engine(dict(header,commands=[t['issued'] for t in old]),sample)
            for a,b in zip(out['warm'],old,strict=True):
                assert a['issued']==b['issued'] and a['measured']==b['measured']
                steps.append(a['steps'])
            return dict(warm=[],idle=out['idle'])
        return engine(header,sample)
    def frames(previous,w,at):
        if previous is not marker:
            return transfer(previous,w,at)
        tape = iter(steps)
        w.times[0] = (-55-len(history[0]['warm']))/30.
        for a in history:
            for t in range(-55-len(a['warm']),60):
                w.advance(t,next(tape))
            assert w.times[-1]==2.
            transfer(w,w,at)
        assert next(tape,None) is None
    class Ready:
        @staticmethod
        def read(x):
            return learner.read(dict(wrist=x))
    with patch.object(play,'transfer',frames),source.ORIGINAL(restore,g,item,marker,Ready()) as out:
        yield out


def generate(slot):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (play.previous.source.parent.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(play.SCRIPT) as engine):
        for g,history,item,k in offers(slot):
            key,level,angle,j = item[0]
            for role in ROLES:
                learner = memory(history,role)
                with resume(engine,g,item,history,learner) as (initial,policy,worlds),job.pair.stream(policy) as act:
                    out = sim.motor.offer(key,role,body,lambda header,obs:act(None,obs))
                    assert len(worlds)==1
                rows.append(dict(out,**initial,level=level,angle=angle,offer=j,estimate=initial['cue']['estimate'],
                                 parent=history[-1]['seed'],scenario=k))
                print(slot,key['seed'],role,len(out['contacts']),out['end'],flush=True)
    sim.play.save(path(slot),rows)
    print('CPU',process_time()-begin)


if __name__=='__main__':
    generate(int(sys.argv[1]))
