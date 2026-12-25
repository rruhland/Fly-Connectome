"""CL991. Simulation-only replay of the failed CL989 held descent."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import visual_updates as source,descent_shape_score as shape
from .cross_view import view,job,motor,sim,trial,throw,PRIOR
from .cross_view_score import score
from .flight_lessons_score import load

ROOT = Path('artifacts/cl991_descent_replay')


def permit(marks):
    return shape.assess(marks)['veto'] and shape.envelope.replay(marks)['grants']['either'] is not None


class Checked(sim.motor.motion.Identity):
    def __init__(self):
        super().__init__()
        self.marks = []
        self.denied = False

    def observe(self,row,wrist,now):
        gate = super().observe(row,wrist,now)
        if not self.denied:
            self.marks.append(dict(gate=gate,face=row['face'],ball=row['ball'],wrist=wrist))
            if gate['verified']:
                self.denied = not permit(self.marks)
        if self.denied:
            self.allowed = False
            gate = dict(gate,verified=False)
        return gate


def compare(before,after):
    assert before['prefix']==after['prefix']
    i = next(i for i,d in enumerate(before['detections']) if d['gate']['verified'])
    new = after['detections']
    assert before['detections'][:i]==new[:i]
    assert before['detections'][i]==dict(new[i],gate=dict(new[i]['gate'],verified=True))
    assert not any(d['gate']['verified'] for d in new)
    origin = after['prefix']['origin']
    def inspect(r):
        moving = [t for t in r['trace'] if t['issued']!=origin]
        q = np.asarray([t['measured'] for t in r['trace']])
        return dict(allowed=any(t['obs']['allowed'] for t in r['trace']),
                    started=any(t['started'] for t in r['trace']),
                    first=moving[0]['i'] if moving else None,away=len(moving),
                    different=sum(t['issued']!=u['issued'] for t,u in zip(r['trace'],r['trace'][1:])),
                    excursion=float(np.linalg.norm(q-q[0],axis=1).max()))
    a,b = inspect(before),inspect(after)
    assert a['started'] and a['away'] and not b['started'] and not b['allowed'] and not b['away']
    assert all(t['issued']==u['issued'] and t['measured']==u['measured']
               for t,u in zip(before['trace'],after['trace'],strict=True) if t['i']<a['first'])
    return dict(matched=i+1,before=a,after=b)


def main():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(shape.__file__),Path(shape.envelope.__file__),
             Path(source.__file__),Path(sim.motor.motion.__file__),job.pair.host.CAL,trial.prior.STATE,PRIOR}
    old = load(source.ROOT/'results.json',files)
    load(shape.ROOT/'results.json',files)
    changes = []
    for g in range(4):
        rows = sim.play.read(source.path(g))
        for r in rows:
            marks = r['detections']
            n = next((i for i,d in enumerate(marks) if d['gate']['verified']),None)
            if n is not None and not permit(marks[:n+1]):
                changes.append((r['seed'],r['role']))
                if r['role']=='chain':
                    before = r
    assert changes==[(98924,k) for k in source.ROLES]
    assert old['unsafe']=={k:[98924] for k in source.ROLES}
    g = 2
    (key,level,angle,j),place,wrist,offset = list(source.offers(g))[1]
    assert key['seed']==before['seed'] and level is None
    case = key,level,angle,j,before['estimate']
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    with (job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine,
          view(g,key,place,wrist,offset),patch.object(sim.motor.motion,'Identity',Checked)):
        controller = motor.policy(engine,g,'retain')
        with job.pair.stream(controller) as act:
            after = job.run.base.issue((*case[:4],'chain',case[4]),controller,act,body,59)
        after = json.loads(json.dumps(after,allow_nan=False))
        score.timing.timing(after,cost)
        with patch.object(sim.motor.long_offer,'LAST',59),patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)):
            score.audit.prior.verify(after,*job.run.arguments(case,'chain'),motor.policy(engine,g,'retain'))
    result = compare(before,after)
    assert throw.learn(after['detections'],json.loads(PRIOR.read_text())['slope'])['adjusted'] is None
    archive = ROOT/'hold.json.gz'
    sim.play.save(archive,after)
    files.add(archive)
    result.update(changes=changes,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='pins'})


if __name__=='__main__':
    main()
