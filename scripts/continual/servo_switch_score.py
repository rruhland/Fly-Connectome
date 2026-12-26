"""CL1352. Alternate public 60 Hz table, 30 Hz bounce and recorded Desk movements."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import servo_switch as model, phase_transfer as table, servo_profile as profile
from . import ready_feedback_score as records, feedback_motion
from .hold_success import ROOT as BOUNCE

ROOT = Path('artifacts/cl1352_servo_switch')
SOURCE = ROOT.parent/'cl930_pace_games/carry/live-0.json.gz'


def opening(game):
    assert game['complete']
    p = game['points'][0]
    q,ref = np.asarray([o[2:] for o in p['obs'][:120]]).transpose(1,0,2)[:,:,1:4]
    act = np.asarray(p['actions'][:120])[:,1:4]
    u = np.clip(ref+table.STRIDE*act,table.LOW,table.HIGH)
    np.testing.assert_allclose(u[:-1],ref[1:],rtol=0,atol=1.e-12)
    return list(zip(1000*np.arange(len(q))/60,np.rad2deg(u-ref[0]),np.rad2deg(q-q[0]),strict=True))


def run(blocks):
    prior = json.loads(profile.PRIOR.read_text())['broad']
    stream = model.Memory(prior)
    assisted = {}
    result = {}
    labels = []
    for name,block in blocks:
        task = name.split('_')[0]
        expert = assisted.setdefault(task,model.Feedback(prior))
        rows = []
        for key,tape in block:
            stream.begin()
            expert.reset()
            predictions = []
            for _,u,q in tape:
                forecasts = stream.tick(u,q)
                predictions.append(dict(forecasts,known=expert.tick(np.asarray(u),np.asarray(q))))
            actual = np.diff([q for t,u,q in tape],axis=0)
            errors = {k:abs(np.stack([p[k] for p in predictions[:-1]])-actual) for k in predictions[0]}
            rows.append(dict(key=key,n=len(actual),weight=stream.weights.tolist(),
                             early={k:float(v[:5].mean()) for k,v in errors.items()},
                             all={k:float(v.mean()) for k,v in errors.items()},
                             same=sum(float(w) for w,label in zip(stream.weights[2:],labels,strict=True)
                                      if label==task)))
            stream.finish()
            labels.append(task)
        result[name] = dict(rows=rows,first=rows[0]['all'],early={k:float(np.mean([r['early'][k] for r in rows]))
                                                                 for k in errors},
                            all={k:float(np.average([r['all'][k] for r in rows],weights=[r['n'] for r in rows]))
                                 for k in errors})
    return result


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',SOURCE,profile.PRIOR,*(Path(m.__file__) for m in
             (model,table,profile,profile.logs,records,feedback_motion)),Path(__file__).with_name('cross_axis.py')}
    with gzip.open(SOURCE) as f:
        games = json.load(f)['games']
    assert len(games)==24
    saved = profile.logs.recorded()
    desk = list(profile.logs.read(StringIO(saved)))
    assert [int(k) for k,tape in desk]==list(range(41,59))
    runs = []
    for g in range(4):
        path = BOUNCE/'new'/'initial'/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            bounce = [(r['seed'],profile.native(records.convert(r))) for r in json.load(f)[:8]]
        assert all(len(t)>1 for _,t in bounce)
        points = [(i,opening(games[i])) for i in range(6*g,6*g+6)]
        runs.append(run([('table',points[:3]),('sim',bounce[:4]),('desk',desk[:10]),
                         ('table_return',points[3:]),('sim_return',bounce[4:]),('desk_return',desk[10:])]))
    stats = {}
    for block,d in runs[0].items():
        stats[block] = {w:{k:float(np.mean([r[block][w][k] for r in runs])) for k in d[w]}
                        for w in ('first','early','all')}
        print(block,{k:round(v,5) for k,v in stats[block]['all'].items()})
    d = dict(stats=stats,runs=runs,recordings={profile.logs.SOURCE:sha256(saved.encode()).hexdigest()},
             cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                            for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
