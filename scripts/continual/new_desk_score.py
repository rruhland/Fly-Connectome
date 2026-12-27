"""CL1804. Paired identity, availability, reacquisition and physical lead."""
from collections import Counter
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import new_desk as bench, camera_reuse as recall, side_realism as util

ROOT = bench.ROOT
ROLES = ('reset','retrieve','recent','restart','no_area','no_curve','shift')


def read(seq):
    path = ROOT/f'panel-{seq}.json.gz'
    d = json.loads(gzip.decompress(path.read_bytes()))
    assert all(util.digest(k)==v for k,v in d['pins'].items())
    assert len(d['rows'])==15
    for i,row in enumerate(d['rows']):
        assert (seq,*divmod(i,5))==(row['seq'],row['g'],row['k'])
        assert row['fall']['seed']==bench.release(seq,*divmod(i,5)).seed
        assert row['setup']['seed']==bench.install(seq,row['g']).seed
        assert len(row['targets'])==2
        for j,views in enumerate(row['targets']):
            state = views['genuine']['context']
            for key,r in views.items():
                assert r['label']['t']==row['stamps'][j-2]
                q = r['context']
                if state is not None:
                    assert all(q[k]==v for k,v in state.items() if k!='marks')
                else:
                    assert q is None
    return d


def select(x,history,role):
    if role not in ROLES:
        raise ValueError(role)
    if x is None:
        return dict(center=None,local=False,area=None,power=None,n=0)
    if role=='shift':
        history = [dict(r,key=history[(i+len(history)//2)%len(history)]['key'])
                   for i,r in enumerate(history)]
    if role!='reset':
        history = history[-4:] if role=='recent' else sorted(history,key=lambda r:
              np.linalg.norm((np.array(x['key'])-r['key'])/recall.SCALE))[:4]
    mode = role if role in ('reset','no_area','no_curve') else 'carry'
    return recall.measure(x,history,mode)


def assess(row,j,history,role):
    frames = row['targets'][j]
    genuine = frames['genuine']
    ref = genuine['label']
    truth = np.asarray(ref['center'])
    r = ref['r']
    def distance(value):
        return float(np.linalg.norm(truth-value)/r) if value is not None else None
    pred = {k:select(x['context'],history,role) for k,x in frames.items()}
    proposal = pred['genuine']
    neg = [k for k in pred if k!='genuine']
    raw = genuine['ordinary']
    zero = raw is None
    observed = distance(raw[:2]) if not zero else None
    e = distance(proposal['center'])
    used = zero and e is not None
    s = genuine['context']
    return dict(seq=row['seq'],g=row['g'],k=row['k'],seed=row['fall']['seed'],held=row['fall']['held'],
        omitted=row['missing'] is not None,j=j,post=row['setup']['post'],occlusion=ref['hidden'],
        age=ref['read']-ref['t'],lead=ref['until'],raw_error=observed,
        raw_hits=[k for k in neg if frames[k]['ordinary'] is not None],
        eligible=zero,prepared=s is not None,forecast=s is not None and s['prediction'] is not None,
        error=e,accepted=used,correct=used and e<=.5,wrong=used and e>.5,**proposal,
        hits=[k for k in neg if pred[k]['center'] is not None],
        false=[k for k in neg if pred[k]['center'] is not None and frames[k]['ordinary'] is None])


def stream(panel,role):
    rows = []
    history = []
    for d in panel:
        if role=='restart' and not d['k']:
            history = []
        rows.extend(assess(d,j,history,role) for j in range(2))
        if d['post'] is not None:
            history.append(d['post'])
    return rows


def summary(rows):
    def count(key):
        return sum(x[key] for x in rows)
    def hist(key):
        return dict(Counter(k for r in rows for k in r[key]))
    return dict(count=len(rows),prepared=count('prepared'),forecasts=count('forecast'),eligible=count('eligible'),
        candidates=sum(x['center'] is not None for x in rows),
        correct=count('correct'),wrong=count('wrong'),accepted=count('accepted'),
        early=sum(x['correct'] and x['lead']>0 for x in rows),
        early_offers=sum(x['eligible'] and x['lead']>0 for x in rows),
        raw_correct=sum(x['raw_error'] is not None and x['raw_error']<=.5 for x in rows),
        raw_false=hist('raw_hits'),substitute=hist('hits'),false=hist('false'),
        lead_ms=np.percentile([x['lead']*1000 for x in rows],[0,50,100]).tolist() if rows else None)


def compare(a,b):
    result = dict(saved=[],lost=[],wrong=[],false=[],held=[],empty=[])
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ('seed','j','eligible','held'))
        key = [x['seed'],x['j']]
        if x['held']:
            if x['center'] is not None and y['center'] is None:
                result['held'].append(key)
        elif x['correct']!=y['correct']:
            result['saved' if x['correct'] else 'lost'].append(key)
        if x['wrong'] and not y['wrong']:
            result['wrong'].append(key)
        if 'empty' in x['hits'] and 'empty' not in y['hits']:
            result['empty'].append(key)
        for k in sorted(set(x['false'])-set(y['false'])):
            result['false'].append([*key,k])
    return result


def passed(d,n):
    return (not any(v for k,v in d.items() if k!='saved') and len(d['saved'])>=n
            and len({(seed-1804200)//15 for seed,j in d['saved']})>=2)


def evaluate(series):
    results = {}
    for role,rows in series.items():
        trials = [r for r in rows if not r['held']]
        groups = dict(all=trials,held=[r for r in rows if r['held']],
            first=[r for r in trials if not r['k']],post=[r for r in trials if r['occlusion']>.01],
            clear=[r for r in trials if r['occlusion']<=.01],gap=[r for r in trials if r['omitted']],
            intact=[r for r in trials if not r['omitted']],early=[r for r in trials if r['j']==0],
            late=[r for r in trials if r['j']==1])
        for j,name in enumerate(('initial','change','restore')):
            groups[name] = [r for r in trials if r['g']==j]
        d = results[role] = {k:summary(x) for k,x in groups.items()}
        d['reset_diff'] = compare(rows,series['reset'])
        d['restore_diff'] = compare([r for r in rows if r['g']==2],
                                    [r for r in series['restart'] if r['g']==2])
        d['passes'] = passed(d['reset_diff'],4)
        d['retains'] = passed(d['restore_diff'],2)
    return results


def main():
    start = process_time()
    data = [read(i) for i in range(8)]
    series = {k:[r for d in data for r in stream(d['rows'],k)] for k in ROLES}
    report = evaluate(series)
    for k,r in report.items():
        print(k,r['all']['correct'],r['all']['wrong'],r['all']['false'],r['passes'],r['retains'])
    files = [Path(__file__),Path(recall.__file__),*[ROOT/f'panel-{i}.json.gz' for i in range(8)]]
    payload = dict(stats=report,rows=series,cpu=sum(d['cpu'] for d in data)+process_time()-start,
                   pins=util.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
