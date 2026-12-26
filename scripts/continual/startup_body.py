"""CL1331. Test the command effect of a profile acquired from ordinary Ready logs."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arm_profile as arm, ready_report as reader, ready_feedback_score as ready
from . import joint_energy as motor, momentum_data, desk_motion

ROOT = Path('artifacts/cl1331_startup_body')
MODES = ('calibrated','broad','one','online','crossed','generic','desk','desk_online')


def body(profile):
    return profile.model.w.reshape(3,8)[:,:3].sum(axis=1)


def real(history):
    earlier,fresh = arm.Profile(),arm.Profile()
    for key,tape in history[:10]:
        earlier.follow(tape)
    saved = earlier.save()
    scores = []
    for key,tape in history[10:]:
        report = dict(id=key)
        for name,m in [('continuing',earlier),('fresh',fresh),('frozen',arm.Profile(saved))]:
            b = body(m)
            x = m.follow(tape)
            report[name] = dict(body=b.tolist(),error=arm.grade(x[:5])['mae'])
        scores.append(report)
    return saved,scores


class Session:
    def __init__(self,saved):
        self.profile = arm.Profile()
        self.local = arm.Profile(saved)
        self.initial = body(self.profile)
        self.prior = body(self.local)
        self.first = None

    def choices(self,calibrated):
        a = body(self.profile)
        return dict(calibrated=calibrated,broad=self.initial,one=self.initial if self.first is None else self.first,
                    online=a,crossed=a[[1,0,2]],generic=np.full(3,.75),desk=self.prior,desk_online=body(self.local))

    def update(self,record):
        tape,_ = reader.native(record)
        if not tape:
            return False
        self.profile.follow(tape)
        self.local.follow(tape)
        if self.first is None:
            self.first = body(self.profile)
        return True


def screen(test,saved,source,module,role,w):
    source_rows = json.loads(source.read_text())['rows']
    scores = []
    for g in range(4):
        m = Session(saved)
        raw = [r for r in module.play.sim.play.read(module.path(g)) if r['role']==role and r['offer']<8]
        for r,t in zip(source_rows[8*g:8*g+8],raw,strict=True):
            assert r['seed']==t['seed']
            item = dict(seed=r['seed'],offer=t['offer'],group=g,scored='params' in r)
            if item['scored']:
                estimates = m.choices(r['response'])
                r['incoming'] = -t['trace'][r['cut']]['effect']['request']['incoming']
                u = np.concatenate([motor.act(dict(r,response=estimates[k]),w,.55) for k in MODES])
                hits = [motor.reward(test,r,u,e) for e in (.54,.61)]
                item.update(body={k:np.array(v).tolist() for k,v in estimates.items()},
                            wins=[win.tolist() for _,_,win in hits],rises=[h[:,1].tolist() for _,h,_ in hits])
            item['lesson'] = m.update(ready.convert(t))
            scores.append(item)
    return scores


def summarize(rows):
    stats = {}
    for k,offers in dict(first=[0],next=[1],rest=range(2,8),all=range(8)).items():
        take = [r for r in rows if r['offer'] in offers and r['scored']]
        wins = np.concatenate([r['wins'] for r in take])
        rises = np.concatenate([r['rises'] for r in take])
        online = wins[:,3:4]
        stats[k] = dict(n=len(wins),wins=wins.sum(axis=0).tolist(),rise=rises.mean(axis=0).tolist(),
                        gains=(online&~wins).sum(axis=0).tolist(),lost=(~online&wins).sum(axis=0).tolist())
    return stats


def main():
    start = process_time()
    raw = arm.logs.recorded()
    history = list(arm.logs.read(StringIO(raw)))
    assert [int(key) for key,_ in history]==list(range(41,59))
    saved,desk = real(history)
    w = np.array(json.loads(motor.MODEL.read_text())['w'])[None]
    groups = {}
    with motor.data.fork.runtime() as test:
        for source,module,role in [(momentum_data.DATA,momentum_data.slide.run,'online'),
                                   (desk_motion.DATA,desk_motion.run,'nearest')]:
            groups[module.ROOT.name] = screen(test,saved,source,module,role,w)
    stats = {k:summarize(r) for k,r in groups.items()}
    stats['all'] = summarize(sum(groups.values(),[]))
    print(MODES)
    for k,s in stats.items():
        print(k,s['all']['wins'],np.round(np.array(s['all']['rise'])*1000,1))
    print({k:round(float(np.mean([r[k]['error'] for r in desk])),5) for k in ('fresh','continuing','frozen')})
    s = motor.ROOT/'results.json'
    files = {Path(__file__),s,ROOT/'PROTOCOL.md',arm.PRIOR,Path(arm.__file__),Path(reader.__file__),
             Path(ready.__file__),Path(ready.source.__file__),Path(momentum_data.__file__),
             Path(ready.source.source.__file__),*map(Path,json.loads(s.read_text())['pins'])}
    d = dict(groups=groups,real=desk,source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
             modes=MODES,stats=stats,cpu=process_time()-start,pins={
             str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
