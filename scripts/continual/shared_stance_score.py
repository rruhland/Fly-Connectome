"""CL1112. Rebuild plans and separate forecast accuracy from useful movement."""
from pathlib import Path
from time import process_time
import numpy as np
from . import shared_stance_trials as job,swing_score as common
from .shared_stance_trials import ROOT,study,engine,POSTURES,PREDICT,prior,load,worker,digest


def grade(rows):
    def outcomes(name):
        a = np.array([r['scores'][name]['wins'] for r in rows])
        return a[:,0],a.all(1)
    def cases(mask):
        return [[r['game'],r['leg']] for r,b in zip(rows,mask) if b]
    old,robust = outcomes('original')
    result = {}
    for k in rows[0]['scores']:
        legal,stable = outcomes(k)
        x = [r['scores'][k] for r in rows]
        result[k] = dict(n=len(rows),rejected=sum(bool(o['reason']) for o in x),hit=sum(o['hit'] for o in x),
            legal=int(legal.sum()),saved=cases(legal&~old),lost=cases(old&~legal),
            stable=int(stable.sum()),stable_saved=cases(stable&~robust),stable_lost=cases(robust&~stable),
            rescues=cases(stable&~old),variation=float(np.mean([o['variation'] for o in x])),
            changed=sum(o['stamp']!=r['scores']['carry']['stamp'] for o,r in zip(x,rows)))
    return result


def main():
    start = process_time()
    files = {Path(__file__),Path(common.__file__)}
    lesson,index = job.records(files)
    cap = np.array(lesson['cap'])
    limits = engine.motor.Motor(False).limits[:,:5]
    train,tests,_ = study.data(files)
    poses,records = study.learn(train,tests,cap,limits,np.array(lesson['poses']['mixed']))
    assert poses==lesson['poses'] and records==lesson['records']
    errors = {k:float(np.mean([np.linalg.norm(np.subtract(r['rates'][k],r['label'])) for r in records]))
              for k in PREDICT}
    rows,cpu = [],lesson['cpu']
    for slot in range(4):
        d = common.read(slot,ROOT,files)
        cpu += d['cpu']
        for row in d['rows']:
            r = index.pop((row['id'],row['leg']))
            for name in POSTURES:
                ref = np.array(r['ref'] if name=='usual' else poses[name])
                for k,(tape,i) in job.commands(name,r,ref,limits,cap).items():
                    s = row['scores'][k]
                    assert i==s['choice'] and s['stamp']==prior.study.prior.stamp(tape)
            rows.append(row)
    assert not index and len(rows)==113 and sum(r['warning'] for r in rows)==30
    rows.sort(key=lambda r:(r['game'],r['leg']))
    stats = dict(all=grade(rows),low=grade([r for r in rows if r['f'][1]<1.1]),
                 warnings=grade([r for r in rows if r['warning']]),
                 other=grade([r for r in rows if not r['warning']]),
                 first=grade([r for r in rows if r['game']<36]),last=grade([r for r in rows if r['game']>=36]))
    for k,v in stats['all'].items():
        print(k,v['legal'],v['stable'],len(v['saved']),len(v['lost']),len(v['rescues']),v['rejected'],
              stats['warnings'][k]['legal'],stats['low'][k]['legal'],round(v['variation'],3))
    cpu += process_time()-start
    print(cpu)
    worker._write(ROOT/'results.json',dict(stats=stats,errors=errors,poses=poses,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    main()
