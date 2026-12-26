"""CL1301. Distinguish measured lag after movement from the forecast before it."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
from . import ready_feedback_score as replay, ready_lag as trial, drop_start, frame_play

ROOT = Path('artifacts/cl1301_ready_lag')


def check(n):
    history = []
    for j,r in enumerate(r for r in replay.panel.read(n) if r['role']=='online'):
        g = j//8
        if not r['offer']:
            h = trial.History()
            smooth,fixed = trial.core.Replay(),trial.core.Replay()
        item = replay.convert(r)
        state = h.observe(item)
        smooth.delay = state['smooth']*.001
        results = dict(last=state.pop('feedback'),smooth=smooth.drop(item),fixed=fixed.drop(item))
        ms = drop_start.SIDE[g][int(1<=r['offer']<5)]
        t = next((t['obs']['now'] for t in r['trace'] if t['started']),None)
        actual = 1000*(r['contacts'][1]['time']-t) if t is not None and len(r['contacts'])>1 else None
        times = {k:v['forecast_ms'] for k,v in results.items() if 'forecast_ms' in v}
        history.append(dict(**state,fixed=40,seed=r['seed'],j=r['offer'],age=ms,room=g,contact=actual,forecasts=times))
    def summary(rows):
        valid = [r for r in rows if r['measurement']]
        timed = [r for r in rows if r['contact'] is not None and len(r['forecasts'])==3]
        return dict(n=len(rows),seen=len(valid),timed=len(timed),
                    observed=mean(abs(r['measurement']['ms']-r['age']) for r in valid) if valid else None,
                    clock={k:mean(abs(r[k]-r['age']) for r in rows) for k in results},
                    timing={k:mean(abs(r['forecasts'][k]-r['contact']) for r in timed) for k in results} if timed else {})
    stats = {name:summary([r for r in history if r['j'] in ids])
             for name,ids in dict(first=[0],later=range(1,8),shift=[1,5],same=[2,3,4,6,7],all=range(8)).items()}
    return dict(history=history,stats=stats)


def main():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),Path(drop_start.__file__),Path(frame_play.__file__),
             ROOT/'PROTOCOL.md',*map(Path,json.loads((replay.ROOT/'results.json').read_text())['pins'])}
    data = {}
    for n in (1296,1295,1272):
        files.update(replay.panel.paths(n))
        data[n] = check(n)
        print(n,data[n]['stats']['later'])
    d = dict(data=data,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
