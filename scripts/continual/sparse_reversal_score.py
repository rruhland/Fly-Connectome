"""CL1738. Compare saved-record fits with independent physical labels only after extraction."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from . import sparse_reversal as fit, ready_optical_check_score as convert
from . import ready_optical_cadence as cadence

ROOT = Path("artifacts/cl1738_sparse_reversal")
OUT = ROOT/"scores.json.gz"
INPUTS = dict(slow="cl1421_sparse_camera/vision/local/part",
              erase="cl1693_response_trial/erase",
              position="cl1705_ready_position_trial/prior",
              switch="cl1709_plant_switch/prior",
              prior="cl1726_adaptive_level/prior",
              adapt="cl1726_adaptive_level/adapt")


def perturb(record, angle, rng):
    d = convert.rotate(record, angle)
    stamps = {}
    r = median([m[1][2] for m in d['marks'] if m[1]][:3])
    for sample, marks in zip(d['samples'], d['marks'], strict=True):
        t = sample['stamp']
        stamps[t] = sample['stamp'] = min(sample['sampled'], t+rng.uniform(-.003,.003))
        for mark in marks[:2]:
            if mark:
                for j in (0,1):
                    mark[j] += rng.gauss(0, .75*r/20.)
    d['table_outlines'] = [[stamps[t],convert.rotate_shape(s,rng.gauss(0,.35))]
                           for t,s in d['table_outlines']]
    return d


def mirror(record):
    d = deepcopy(record)
    x = record['survey']['blade'][0]
    for m in d['marks']:
        for p in m[:2]:
            if p:
                p[0] = 2*x-p[0]
    d['table_outlines'] = [[t,[[a,-b],[-c,e]]] for t,((a,b),(c,e)) in d['table_outlines']]
    return d


def extract(d):
    if d['active'] is None:
        for fn in (fit.inspect,fit.base.inspect):
            try:
                fn(d)
            except ValueError as e:
                assert str(e)=='No recorded activation'
            else:
                raise AssertionError('Failed to abstain')
        return dict(reason="inactive"), {}
    result = fit.inspect(d)
    prior = fit.base.inspect(d)
    prior = dict(drift=prior['drift_mm_s'], tilt=prior['blade_minus_gravity_deg'])
    return result, prior


def evaluate(row, actor, group):
    d = convert.convert(row)
    if actor!='slow' and d['active'] is not None:
        d = cadence.thin(d,2,(0,))
    result, old = extract(d)
    reflected = fit.inspect(mirror(d)) if d['active'] is not None else {}
    for axis in ('drift','tilt'):
        x,y = result.get(axis),reflected.get(axis)
        assert (x is None and y is None) or abs(x+y)<1.e-6
        assert result.get(axis+'_flag',0)==-reflected.get(axis+'_flag',0)
    rows = [dict(new=result, old=old, angle=0, trial=0)]
    if actor!='adapt' and row['level'] is not None:
        rng = Random(f"1738/{actor}/{group}/{row['seed']}")
        for angle in (-8,8):
            for trial in (1,2):
                result,old = extract(perturb(d,angle,rng)) if d['active'] is not None else extract(d)
                rows.append(dict(new=result, old=old, angle=angle, trial=trial))
    drift = 1000.*row['contacts'][0]['outgoing'][1] if row['contacts'] else None
    tilt = row['angle']+sum(row['trace'][9]['measured'][1:4])
    return [dict(seed=row['seed'],actor=actor,group=group,offer=row['offer'],
                 hold=row['level'] is None,drift=drift,tilt=tilt,**v) for v in rows]


def errors(e):
    return dict(n=len(e),mae=mean(e) if e else None,median=median(e) if e else None,
                worst=max(e,default=None))


def metric(rows,axis,mode):
    threshold = 40 if axis=='drift' else 1
    vals = []
    for r in rows:
        if r[axis] is None:
            continue
        p = r['old' if mode=='old' else 'new']
        v = p.get('no_rotation' if mode=='raw' else axis)
        bands = p.get(axis+'_band') if mode in ('new','strict') else [v,v]
        vals.append((v,r[axis],fit.flag(v,bands,threshold,mode=='strict')))
    valid = [(v,y) for v,y,h in vals if v is not None]
    calls = [(v,y) for v,y,h in vals if h]
    hits = sum(v*y>0 and abs(y)>=threshold for v,y in calls)
    wanted = sum(abs(y)>=threshold for v,y,h in vals)
    wrong = sum(v*y<0 for v,y in calls)
    return dict(**errors([abs(v-y) for v,y in valid]),available=len(vals),
                reversed=sum(v*y<0 for v,y in valid),calls=len(calls),
                hits=hits,wanted=wanted,wrong=wrong,small=sum(abs(y)<threshold for v,y in calls),
                passed=bool(wanted and not wrong and hits>=.6*wanted and hits>=.9*len(calls)))


def summarize(rows):
    out = {}
    for axis in ('drift','tilt'):
        methods = ['new','old','point','strict']+(['raw'] if axis=='drift' else [])
        values = [r for r in rows if r[axis] is not None and
                  all(r[k].get(axis) is not None for k in ('new','old'))]
        out[axis] = {m:metric(rows,axis,m) for m in methods}
        out[axis]['shared'] = {k:errors([abs(r[axis]-r[k][axis]) for r in values])
                               for k in ('new','old')}
    out['reason'] = Counter(r['new']['reason'] for r in rows if 'reason' in r['new'])
    out['groups'] = {f"{a}-{g}":metric([r for r in rows if (r['actor'],r['group'])==(a,g)],
                                          'drift','new') for a,g in
                     sorted(set((r['actor'],r['group']) for r in rows))}
    return out


def matched(rows,reference):
    matches = []
    for r in rows:
        if r['actor']!='prior' or r['trial'] or r['hold'] or r['offer']==0:
            continue
        b = next(s for s in rows if s['actor']=='adapt' and s['seed']==r['seed'])
        a1,a2 = r['new'].get('drift'),b['new'].get('drift')
        chosen = None if a1 is None or a2 is None else int(abs(a2)<abs(a1))
        truth = int(abs(b['drift'])<abs(r['drift']))
        h = [reference[r['seed']][k]['hits'] for k in ('prior','adapt')]
        matches.append(dict(seed=r['seed'],winner=truth,choice=chosen,
                            prior=h[0],adapt=h[1],estimated=h[chosen or 0],actual=h[truth]))
    def score(k):
        points = [p[k] for p in matches]
        return [sum(points)]+[sum(h>=j for h in points) for j in range(1,4)]
    rated = [m for m in matches if m['choice'] is not None]
    return dict(n=len(matches),supported=len(rated),agree=sum(m['winner']==m['choice'] for m in rated),
                score={k:score(k) for k in ('prior','adapt','estimated','actual')},rows=matches)


def run():
    files = [Path(__file__),ROOT/'PROTOCOL.md']+[Path(m.__file__) for m in
                                                   (fit,fit.base,cadence,convert)]
    rows,reference = [],{}
    for actor,folder in INPUTS.items():
        for group in range(4):
            path = ROOT.parent/f'{folder}-{group}.json.gz'
            files.append(path)
            for row in json.loads(gzip.decompress(path.read_bytes())):
                rows.extend(evaluate(row,actor,group))
            if actor=='adapt':
                path = ROOT.parent/f'cl1726_adaptive_level/check-{group}.json'
                files.append(path)
                reference.update({r['seed']:r for r in json.loads(path.read_bytes())['rows']})
    holds = [r for r in rows if r['hold']]
    assert all(r['new']=={'reason':'inactive'} for r in holds)
    summary = {}
    for slow in (True,False):
        source = [r for r in rows if not r['hold'] and r['actor']!='adapt' and
                  (r['actor']=='slow')==slow]
        for stress in (False,True):
            part = [r for r in source if bool(r['trial'])==stress]
            assert len(part)==(32 if slow else 96)*(4 if stress else 1)
            summary[('slow' if slow else 'alternate')+('_stress' if stress else '')] = summarize(part)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    return dict(holds=len(holds),summary=summary,matched=matched(rows,reference),rows=rows,pins=pins)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    args = p.parse_args()
    result = run()
    blob = json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    for k,v in result['summary'].items():
        print(k,v['reason'])
        for a in ('drift','tilt'):
            print(a,v[a]['new'],v[a]['old'])
    print(result['holds'],result['matched'])
    if args.record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob,mtime=0))
    elif gzip.decompress(OUT.read_bytes())!=blob:
        raise ValueError('Replay mismatch')


if __name__=='__main__':
    main()
