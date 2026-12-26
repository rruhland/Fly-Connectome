"""CL1300. Parity and independent memory replay from numeric marks and encoders."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np
from . import ready_feedback as core, ready_report_score as source, opening_replay as motion
from . import rise_update_score as panel

ROOT = Path('artifacts/cl1300_ready_feedback')
W = ROOT.parent/'cl1295_sliding_skill/weights.json'


def export():
    table = json.loads(panel.G.read_text())['symmetric']
    weights = [f['w'] for f in json.loads(W.read_text())['folds']]
    return dict(table=[[r[0],r[3]] for r in table],lever=motion.LEVER.tolist(),
                w=np.mean(weights,axis=0).tolist())


def convert(row):
    data = source.simulated(row)
    # Reference from the first five rest detections only, before activation.
    faces = [m[0] for m,s in zip(data['marks'],data['samples'],strict=True)
             if m[0] and s['sampled']< (data['active'] or 100.)][:5]
    if faces:
        data['survey'] = dict(blade=np.median(faces,axis=0).tolist())
    for m in data['marks']:
        if m[0]:
            m[0] = m[0][:2]
    data['onset'] = dict(wrist=[None if not d['wrist'] or not d['wrist']['ball'] else
                                [100+d['wrist']['stamp']]*2 for d in row['detections']])
    offset = row['offer']*4.
    for t in data['samples']+data['exchanges']:
        for k in ('stamp','sampled'):
            if k in t:
                t[k] += offset
    for q in data['onset']['wrist']:
        if q:
            q[0] += offset
            q[1] += offset
    if data['active'] is not None:
        data['active'] += offset
    return data


def compare(r,out):
    trace = [t for t in r['trace'] if t['started']]
    first = next((t for t in trace if t['opening']),None)
    row = dict(seed=r['seed'],offer=r['offer'],state=out['state'],matches=0,available=0,full=0,clipped=0)
    if not first:
        assert 'forecast_ms' not in out
        return row
    start = trace[0]['obs']['now']
    o = first['opening']
    row.update(prior=out['prior'],ratio=o['ratio'],prior_error=abs(out['prior']-o['ratio']),
               old=1000*(o['time']-.5-start),new=out.get('forecast_ms'))
    if row['new'] is not None:
        row['timing'] = abs(row['old']-row['new'])
    if len(r['contacts'])>1:
        row['actual'] = 1000*(r['contacts'][1]['time']-start)
    lesson = next((t['effect']['ratio'] for t in trace if t['effect']['ratio'] is not None),None)
    row.update(lesson=out['lesson'],original=lesson)
    if lesson is not None and out['lesson'] is not None:
        row['error'] = abs(lesson-out['lesson'])
    origin = old = np.array(r['prefix']['origin'][1:4])/core.STEP
    proposals = {round(v['ms'],3):v for v in out['proposals']}
    for t in trace:
        if t['stopped']:
            break
        now = t['obs']['now']
        actual = np.array(t['issued'][1:4])/core.STEP
        if o['ratio']<=.58 and t['opening'] and (o['time']-now-.5)*30>=-.5:
            row['full'] += 1
            proposal = proposals.get(round((now-start)*1000,3))
            if proposal:
                row['available'] += 1
                before = old+proposal['delta']
                after = np.clip(before,-34,34)
                row['clipped'] += int(np.any(before!=after))
                row['matches'] += int(proposal['share']==1 and np.array_equal(actual,after))
        old = actual
    return row


def summarize(rows):
    def avg(v):
        return mean(v) if v else None
    return dict(active=sum('prior' in r for r in rows),forecast=sum('timing' in r for r in rows),
                later=avg([r['prior_error'] for r in rows if 'prior_error' in r and r['offer']]),
                timing=avg([r['timing'] for r in rows if 'timing' in r]),
                worst=max(r['timing'] for r in rows if 'timing' in r),
                lessons=sum('error' in r for r in rows),mae=avg([r['error'] for r in rows if 'error' in r]),
                absent=[r['seed'] for r in rows if r.get('original') is not None and not r.get('lesson')],
                extra=[r['seed'] for r in rows if r.get('lesson') and not r.get('original')],
                impact=avg([abs(r['new']-r['actual']) for r in rows if 'actual' in r and 'timing' in r]),
                **{k:sum(r[k] for r in rows) for k in ('matches','full','available','clipped')})


def main():
    start = process_time()
    model = export()
    core.MODEL.write_text(json.dumps(model,allow_nan=False)+'\n')
    files = {Path(__file__),Path(core.__file__),Path(source.__file__),Path(source.source.__file__),
             Path(motion.__file__),Path(panel.__file__),core.MODEL,W,panel.G,ROOT/'PROTOCOL.md'}
    results = {}
    for n in (1296,1295):
        files.update(panel.paths(n))
        results[n] = {}
        for mode in ('matched','delay','prior','online','fixed'):
            rows = []
            for r in panel.read(n):
                if r['role']!='online':
                    continue
                if not r['offer'] or mode not in ('online','delay'):
                    session = core.Replay(model,r['delay_ms'] if mode in ('matched','delay') else 40,
                                          r['optical_prior'] if mode in ('matched','prior') else .55)
                record = convert(r)
                if n==1296 and r['offer']<2 and r['seed']<129610:
                    p = ROOT/'example'/f"drop-{r['offer']}.json"
                    p.parent.mkdir(exist_ok=True)
                    p.write_text(json.dumps(record,allow_nan=False)+'\n')
                    files.add(p)
                result = session.drop(record)
                rows.append(compare(r,result))
            s = summarize(rows)
            results[n][mode] = dict(summary=s,rows=rows)
            print(n,mode,s)
    d = dict(data=results,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
