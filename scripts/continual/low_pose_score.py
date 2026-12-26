"""CL1187. Compare the same retrospective diagnostic across cameras and movements."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

from . import low_pose as tool,pose_attribution as credit

ROOT = Path('artifacts/cl1187_low_pose')


def simulated(r):
    marks = tool.eye.sim_marks(r['detections'])
    begin = next((d['gate']['read'] for d in r['detections'] if d['gate']['verified']),None)
    if begin is None:
        return dict(first=None,second=None,why='no activation')
    trace = [(1000*(t['obs']['now']-begin),t['issued'][1:4],t['encoder'])
             for t in r['trace'] if t['obs']['now']>=begin]
    row = tool.review(marks,trace)
    if not r['contacts']:
        return row
    at = (r['contacts'][0]['time']-begin)*1000
    sensor = tool.sample(trace,at)
    if sensor is None:
        return dict(row,why='contact outside trace')
    forecast = credit.pose(r['trace'])
    low = row['first'] and row['first']['samples'][1]
    row.update(at=at,observed=sensor['q'],estimates=dict(still=0.,
               optical=None if forecast is None else forecast-sum(trace[0][2]),
               low=None if low is None else low['q']))
    return row


def summary(rows):
    def describe(name):
        events = [r[name] for r in rows if r[name]]
        p = [r['samples'][1] for r in events if r['samples'][1] and r['samples'][1]['target'] is not None]
        spans = [b-a for r in events if r['interval'] for a,b in [r['interval']]]
        return dict(lows=len(events),usable=len(p),complete=len(spans),
                    width=median(spans) if spans else None,
                    motion=median(abs(t['q']) for t in p) if p else None,
                    target=median(abs(t['target']) for t in p) if p else None,
                    gap=median(abs(t['q']-t['target']) for t in p) if p else None)
    common = [r for r in rows if 'estimates' in r and None not in r['estimates'].values()]
    score = {k:mean(abs(r['observed']-r['estimates'][k]) for r in common)
             for k in common[0]['estimates']} if common else {}
    return dict(n=len(rows),first=describe('first'),second=describe('second'),matched=len(common),mae=score)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[Path(m.__file__) for m in
             (tool,tool.joints,tool.spot,tool.eye,credit)]}
    images,motor = tool.published()
    data = dict(desk=tool.paired(images,motor))
    assert list(data['desk'])==list(map(str,range(51,59)))
    for name,role in (('cl1184_mixed_install','full'),('cl1183_range_play','range')):
        data[role] = {}
        for g in range(4):
            path = ROOT.parent/name/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                for r in json.load(f):
                    if r['role']==role and r['level'] is not None:
                        data[role][r['seed']] = simulated(r)
        assert len(data[role])==32
    summaries = {k:summary(v.values()) for k,v in data.items()}
    for k,r in summaries.items():
        print(k,r)
    result = dict(rows=data,summary=summaries,lag_ms=tool.LAGS,cpu=process_time()-start,
                  sources={tool.eye.DESK:sha256(images.encode()).hexdigest(),
                           tool.joints.SOURCE:sha256(motor.encode()).hexdigest()},
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
