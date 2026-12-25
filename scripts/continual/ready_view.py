"""CL996. Diagnose if a release could be observed. No motion authority."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import slip_history as longer, failure_repeat as fresh, separation
from .cross_view import sim,job,trial,motor,view
from .slip_history_score import load,score

ROOT = Path('artifacts/cl996_ready_view')


def inspect(detector):
    return dict(lock=detector.lock is not None,
                valid=[bool(t.valid) for t in detector.tips])


def gather(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    data = []
    observe = separation.Clearance.observe

    def capture(self,row,wrist,now):
        state = observe(self,row,wrist,now)
        log.append(dict(inspect(self),read=now))
        return state

    with (longer.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(separation.Clearance,'observe',capture),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine):
        for panel in (longer,fresh):
            rows = (r for r in sim.play.read(panel.path(g)) if r['role']=='filter')
            for item,r in zip(panel.offers(g),rows,strict=True):
                (key,level,angle,j),place,wrist,offset = item
                assert key['seed']==r['seed']
                log = []
                with view(g,key,place,wrist,offset):
                    controller = motor.policy(engine,g,'retain')
                    with job.pair.stream(controller) as act:
                        args = key,level,angle,j,'filter',r['estimate']
                        q = job.run.base.issue(args,controller,act,body,-1)
                for name in ('trace','detections'):
                    prefix = json.loads(json.dumps(q[name],allow_nan=False))
                    assert prefix==r[name][:len(prefix)]
                assert len(log)==len(q['detections']) and len(log)>=10
                snap = log[9]
                data.append(dict(snap,seed=r['seed'],panel=panel.ROOT.name,held=level is None,
                                 granted=any(t['obs']['allowed'] for t in r['trace']),
                                 matched=len(log)))
    return data,process_time()-start


def grade(rows):
    def panel(records):
        def stats(rule):
            return dict(caught=[r['seed'] for r in records if not r['held'] and not r['granted'] and rule(r)],
                        missed=[r['seed'] for r in records if not r['held'] and not r['granted'] and not rule(r)],
                        unnecessary=[r['seed'] for r in records if not r['held'] and r['granted'] and rule(r)],
                        held=[r['seed'] for r in records if r['held'] and rule(r)])
        lock = stats(lambda r:not r['lock'])
        both = stats(lambda r:not r['lock'] or r['valid']!=[True,True])
        return dict(lock=lock,both=both,latest=max(r['read'] for r in records),
                    checks=dict(coverage=len(both['caught'])>=len(both['missed']),
                                false=len(both['unnecessary'])<=1,early=all(r['read']<0 for r in records),
                                extra=len(both['caught'])>=len(lock['caught'])+2))
    return {p.ROOT.name:panel([r for r in rows if r['panel']==p.ROOT.name]) for p in (longer,fresh)}


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(separation.__file__),job.pair.host.CAL,trial.prior.STATE}
    for p in (longer,fresh):
        files.add(Path(p.__file__))
        load(p.ROOT/'results.json',files)
    with ProcessPoolExecutor(4) as pool:
        parts,cpu = zip(*pool.map(gather,range(4)))
    rows = sum(parts,[])
    result = dict(data=rows,panels=grade(rows),cpu=sum(cpu)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['panels'],result['cpu'])


if __name__=='__main__':
    main()
