"""CL1738. Exploratory complementary support and a coherent camera motion counterexample."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from . import sparse_drop_review as tool, sparse_reversal_score as score

ROOT = score.ROOT
OUT = ROOT/'fallback.json.gz'


def translate(data, speed):
    d = deepcopy(data)
    size = median([m[1][2] for m in d['marks'] if m[1]][:3])
    for sample,marks in zip(d['samples'],d['marks'],strict=True):
        dx = min(.6,max(0.,sample['stamp']-d['active']))*speed*size/20.
        for mark in marks[:2]:
            if mark:
                mark[0] += dx
    return d


def row_with_both(row):
    result = tool.combine(row['new'],row['old'].get('drift'))
    flag = result['flag']
    val = result['drift']
    # Reuse the locked sensitivity grader. A veto is represented by a zero-width band at zero.
    report = dict(result,drift_band=[val,val] if flag else [0.,0.])
    assert score.fit.flag(val,report['drift_band'],40.)==flag
    return dict(row,new=report)


def summary(rows):
    merged = [row_with_both(r) for r in rows]
    return dict(combined=score.metric(merged,'drift','new'),
                reversal=score.metric(rows,'drift','new'),
                chord=score.metric(rows,'drift','old'),
                methods=Counter(r['new']['method'] for r in merged),
                conflicts=sum('disagree' in r['new']['note'] for r in merged),
                wrong=[r['seed'] for r in merged if r['new']['flag']*r['drift']<0],
                per_group={f'{a}-{g}':score.metric([r for r in merged if
                           (r['actor'],r['group'])==(a,g)],'drift','new') for a,g in
                           sorted(set((r['actor'],r['group']) for r in merged))})


def run():
    files = [ROOT/'FALLBACK.md',score.OUT,Path(__file__),Path(tool.__file__)]
    original = json.loads(gzip.decompress(score.OUT.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original['pins'].items())
    rows = original['rows']
    seen = {r['seed'] for r in rows}
    reference = {}
    for group in range(4):
        path = ROOT.parent/f'cl1726_adaptive_level/check-{group}.json'
        reference.update({r['seed']:r for r in json.loads(path.read_bytes())['rows']})
    matched = score.matched([row_with_both(r) for r in rows],reference)
    extra = []
    for actor,folder in [('first','cl1680_shared_opening'),('replica','cl1684_opening_replication')]:
        for group in range(4):
            path = ROOT.parent/f'{folder}/fixed-{group}.json.gz'
            files.append(path)
            for r in json.loads(gzip.decompress(path.read_bytes())):
                assert r['seed'] not in seen
                seen.add(r['seed'])
                entries = score.evaluate(r,actor,group)
                extra.extend(entries)
                if r['level'] is None:
                    continue
                d = score.convert.convert(r)
                if d["active"] is None:
                    extra.extend(dict(entries[0],shift=s) for s in (-40,40))
                    continue
                d = score.cadence.thin(d,2,(0,))
                ref = entries[0]
                assert tool.review(d)==tool.combine(ref['new'],ref['old']['drift'])
                for speed in (-40,40):
                    new,old = score.extract(translate(d,speed))
                    extra.append(dict(ref,new=new,old=old,shift=speed))
    panels = {}
    for name,actors,data in [('slow',('slow',),rows),
                             ('alternate',('erase','position','switch','prior'),rows),
                             ('extra',('first','replica'),extra)]:
        for stress in (False,True):
            panel = [r for r in data if r['actor'] in actors and not r['hold']
                     and not r.get('shift') and bool(r['trial'])==stress]
            panels[name+('_stress' if stress else '')] = summary(panel)
    for speed in (-40,40):
        panels[f'shift{speed}'] = summary([r for r in extra if r.get('shift')==speed])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    return dict(stats=panels,matched=matched,extra=extra,pins=pins)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    args = p.parse_args()
    result = run()
    blob = json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    for k,v in result['stats'].items():
        print(k,v['combined'],v['methods'],v['wrong'],v['conflicts'])
        if k.startswith('extra'):
            print('controls',v['chord'],v['reversal'])
    print(result['matched'])
    if args.record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob,mtime=0))
    elif gzip.decompress(OUT.read_bytes())!=blob:
        raise ValueError('Replay mismatch')


if __name__=='__main__':
    main()
