"""CL050. Preparation before the optical trigger using public award timing."""
from pathlib import Path
from statistics import median
from . import early_recovery as early, body_transfer as base
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl050_award_clock')
PLAN = ROOT/'PROTOCOL.md'


def elapsed(pt,k):
    prev = pt['credit'][k-1]
    assert k>0 and prev['legal'] and prev['t']<pt['windows'][k]['t']
    return pt['windows'][k]['t']-prev['t']


def stream(rows,mode,prior=0):
    longest = prior
    result = []
    for r in rows:
        wait = 40 if mode=='fixed' or not longest else longest+2
        lead = max(0,r['gap']-wait)
        result.append(dict(**r,wait=wait,lead=lead))
        if mode=='carry' and r['low']:
            longest = max(longest,r['gap'])
    return result,longest


def grade(rows):
    tp = [r for r in rows if r['lead'] and not r['low']]
    fp = [r for r in rows if r['lead'] and r['low']]
    fn = [r for r in rows if not r['lead'] and not r['low']]
    return dict(n=len(rows),tp=len(tp),fp=len(fp),fn=len(fn),
                precision=len(tp)/max(1,len(tp)+len(fp)),recall=len(tp)/max(1,len(tp)+len(fn)),
                median=median(r['lead'] for r in tp) if tp else 0,
                earlier=sum(r['lead']>r['cue'] for r in tp),
                shorter=sum(r['lead']<r['cue'] for r in tp),
                cue=median(r['cue'] for r in tp) if tp else 0)


def report():
    inputs = [PLAN,early.ROOT/'cases.json',base.ROOT/'cases.json',
              Path(__file__).resolve().relative_to(Path.cwd())]
    panels = {}
    previous = _read(inputs[1])
    for r,b in zip(previous['cases'],_read(inputs[2])['rows'][:61],strict=True):
        assert r['prefix']==b['prefix'] and r['launch']==b['launch']
        f = Path(r['file'])
        assert digest(f)==previous['pins'][str(f)]
        pt = _read(f)['points'][r['point']]
        gap = elapsed(pt,r['leg'])
        panels.setdefault(r['panel'],[]).append(dict(launch=r['launch'],leg=r['leg'],
                        gap=gap,low=b['low'],cue=r['cue_lead']))
    a,b,c = [panels[f'tt{k}'] for k in (2260,2280,2290)]
    ids = lambda rows:{r['launch'] for r in rows}
    assert not (ids(a+c)&ids(b) or ids(a)&ids(c))
    earlier,prior = stream(a,'carry')
    runs = {k:stream(v,'fixed')[0] for k,v in panels.items()}
    runs.update(practice=earlier,frozen=stream(c,'frozen',prior)[0],
                continuing=stream(c,'carry',prior)[0],reset=stream(c,'carry')[0],
                disjoint=stream(a+c,'fixed')[0])
    scores = {k:grade(v) for k,v in runs.items()}
    d = scores['disjoint']
    passed = min(d['precision'],d['recall'])>=.8 and d['median']>=10
    return dict(pins={str(f):digest(f) for f in inputs},prior=prior,runs=runs,
                scores=scores,advance=passed)


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['advance'],out['prior'])
    for k,v in out['scores'].items():
        print(k,v)
