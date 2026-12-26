"""CL1254. Separate public future-observation learning from physical scoring."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

import numpy as np
from . import side_future as player

ROOT = Path('artifacts/cl1254_side_future')
SOURCE = ROOT.parent/'cl1253_drop_start'
KEYS = ('current','shaft','raw','reset','retained')


def forecast(r,carried):
    drop = player.Drop(carried,r['delay_ms']*.001)
    received = []
    predictions = []
    u = r['prefix']['origin'][1:4]
    for t in r['trace']:
        v,lessons = drop.tick(t['obs'],t['encoder'],u)
        received.extend(lessons)
        u = t['issued'][1:4]
        view = t['across']['view'] if t['across'] else None
        now = t['obs']['now']
        x = None
        if view and t['obs']['allowed']:
            m = view['fit']
            x = m['x']+m['v']*(now-m['t']+.001*r['wrist_ms']+player.HORIZON)
        predictions.append(dict(now=now,y=v,x=x))
    return predictions,received


def grade(row,geometry,predictions):
    hits = geometry['landings']
    miss = geometry['edge']
    assert len(hits)==len(row['contacts'])
    for j,h in enumerate(hits+([miss] if miss else []),1):
        if not 2<=j<=4:
            continue
        # The simulator chooses which past fixed-horizon forecast to grade.
        # It never determines when to produce or train the prediction.
        p = next(t for t in reversed(predictions) if t['now']<=h['t']-player.HORIZON+1.e-9)
        lead = h['t']-p['now']
        assert lead<player.HORIZON+1/30+1.e-8
        yield dict(index=j,miss=j>len(hits),lead=lead,x=h['x'],target=h['y'],radius=h['radius'],
                   wrist=p['x'],pred=p['y'])


def run(g,records):
    data = json.load(gzip.open(SOURCE/f'part-{g}.json.gz'))
    labels,crossings,edges = [],[],[]
    for k,group in records.items():
        carried = player.Model()
        rows = [r for r in data if r['offer']<8 and r['role']==k]
        assert len(rows)==8
        for j,r in enumerate(rows):
            assert j==r['offer']
            p,lessons = forecast(r,carried)
            if j==0:
                assert all(t['y'] is None or t['y']['retained']==t['y']['reset'] for t in p)
            geo = next(a for a in group if a['seed']==r['seed'])['recovery']['blade']
            base = dict(room=g,source=k,seed=r['seed'],offer=j,end=r['end'])
            labels.extend(dict(base,**v) for v in lessons)
            crossings.extend(dict(base,**v) for v in grade(r,geo,p))
            if geo['edge']:
                edges.append(dict(base,**geo['edge'],ordinal=len(geo['landings'])+1))
    return labels,crossings,edges


def score(rows):
    usable = [r for r in rows if r['pred']]
    wrist = [1000*abs(r['x']-r['wrist']) for r in rows if r.get('wrist') is not None]
    s = dict(n=len(rows),visible=len(usable),wrist=len(wrist),
             wrist_mae=mean(wrist) if wrist else None)
    if not usable:
        return s
    def error(r,k):
        return 1000*abs(r['pred'][k]-r['target'])
    s['mae'] = {k:mean(error(r,k) for r in usable) for k in KEYS}
    s['gain'] = {}
    for k in ('shaft','reset'):
        gains = [sum(error(r,k)-error(r,'retained') for r in usable if r['room']==g) for g in range(4)]
        s['gain'][k] = dict(rooms=gains,outside=sum(gains)-max(gains))
    return s


def summary(labels,crossings,edges):
    def part(rows):
        return dict(first=score([r for r in rows if not r['offer']]),
                    later=score([r for r in rows if r['offer']]),all=score(rows),
                    from_edge=score([r for r in rows if r['end']=='edge']))
    return dict(public=part(labels),physical=part(crossings),
                by_order={j:score([r for r in crossings if r['index']==j]) for j in (2,3,4)},
                exits=score([r for r in crossings if r['miss']]),
                landings=score([r for r in crossings if not r['miss']]),
                edges=dict(n=len(edges),side=sum(abs(e['y'])>abs(e['x']) for e in edges),
                           side_alone=sum(abs(e['y'])>.076 for e in edges),
                           across_alone=sum(abs(e['x'])>.076 for e in edges),
                           median_mm=1000*median(e['radius']-.076 for e in edges) if edges else None))


def main():
    start = process_time()
    src = SOURCE/'results.json'
    earlier = json.loads(src.read_text())
    groups = earlier['groups']
    streams = ([],[],[])
    for g in range(4):
        for dest,rows in zip(streams,run(g,groups),strict=True):
            dest.extend(rows)
    stats = {k:summary(*[[r for r in stream if r['source']==k] for stream in streams]) for k in groups}
    files = {src,*map(Path,earlier['pins']),Path(__file__),Path(player.__file__),ROOT/'PROTOCOL.md'}
    result = dict(stats=stats,labels=streams[0],crossings=streams[1],edges=streams[2],
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in stats.items():
        s = v['physical']['later']
        print(k,s['visible'],s['n'],s.get('mae'),v['edges'])
    print(result['cpu'])


if __name__=='__main__':
    main()
