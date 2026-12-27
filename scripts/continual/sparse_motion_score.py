"""CL1738. Replay end-user motion checks including delayed motion outside the screen."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from . import sparse_motion_check as tool, sparse_fallback_score as previous

score = previous.score
ROOT = previous.ROOT
OUT = ROOT/'motion.json.gz'


def one(d, source, panel):
    if d['active'] is None:
        try:
            tool.screen(d)
        except ValueError as e:
            assert str(e)=='No recorded activation'
        else:
            raise AssertionError('Failed to abstain')
        before = after = 0
        value = None
    else:
        raw = tool.reader.review(d)
        result = tool.screen(d)
        assert raw['drift']==result['drift_mm_s']
        before,after,value = raw['flag'],result['flag'],raw['drift']
    truth = source['contacts'][0]['outgoing'][1]*1000.
    return dict(seed=source['seed'],panel=panel,drift=truth,value=value,
                before=before,after=after)


def grade(rows,stage):
    values = [dict(drift=r['drift'],new=dict(drift=r['value'],
                    drift_band=[r['value']]*2 if r[stage] else [0.,0.])) for r in rows]
    out = score.metric(values,'drift','new')
    out['opposite'] = [r['seed'] for r in rows if r[stage]*r['drift']<0]
    return out


def run():
    prior = json.loads(gzip.decompress(previous.OUT.read_bytes()))
    initial = json.loads(gzip.decompress(score.OUT.read_bytes()))
    for document in (initial,prior):
        assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in document['pins'].items())
    files = [ROOT/'MOTION.md',previous.OUT,Path(__file__),Path(tool.__file__)]
    sources = dict(score.INPUTS,first='cl1680_shared_opening/fixed',
                   replica='cl1684_opening_replication/fixed')
    rows = []
    for actor,path in sources.items():
        if actor=='adapt':
            continue
        name = 'extra' if actor in ('first','replica') else (
            'slow' if actor=='slow' else 'alternate')
        for group in range(4):
            file = ROOT.parent/f'{path}-{group}.json.gz'
            for source in json.loads(gzip.decompress(file.read_bytes())):
                if source['level'] is None:
                    continue
                d = score.convert.convert(source)
                active = d['active'] is not None
                if active and name!='slow':
                    d = score.cadence.thin(d,2,(0,))
                rows.append(one(d,source,name))
                rng = Random(f"1738/{actor}/{group}/{source['seed']}")
                for angle in (-8,8):
                    for trial in (1,2):
                        perturbed = score.perturb(d,angle,rng) if active else d
                        rows.append(one(perturbed,source,name+'_stress'))
                if name=='extra':
                    for speed,start in [(40,0.),(40,.18),(60,.18)]:
                        for direction in (-1,1):
                            # Keep the original external challenge fixed after the reader repair.
                            size = median([m[1][2] for m in d['marks'] if m[1]][:3])
                            x = tool.translate(d,speed*direction,start,size) if active else d
                            rows.append(one(x,source,f'motion_{start}_{speed}'))
    stats = {}
    for panel in sorted(set(r['panel'] for r in rows)):
        subset = [r for r in rows if r['panel']==panel]
        stats[panel] = {k:grade(subset,k) for k in ('before','after')}
        if panel in prior['stats']:
            assert prior['stats'][panel]['combined']==dict(
                (k,v) for k,v in stats[panel]['before'].items() if k!='opposite')
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    return dict(stats=stats,rows=rows,pins=pins)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    args = p.parse_args()
    result = run()
    blob = json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    for k,v in result['stats'].items():
        print(k,v)
    if args.record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob,mtime=0))
    elif gzip.decompress(OUT.read_bytes())!=blob:
        raise ValueError('Replay mismatch')


if __name__=='__main__':
    main()
