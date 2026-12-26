"""Measure follow-through on unchanged streams and on corrected play."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np
from . import pose_forecast as model,edge_track

ROOT = Path('artifacts/cl1261_pose_forecast')
SOURCE = ROOT.parent/'cl1251_clip_play'
REFERENCE = ROOT.parent/'cl1253_drop_start'
PLAY = ROOT.parent/'cl1260_edge_play'


def stream(r,learner):
    eye = edge_track.Track(r['delay_ms']*.001)
    learner.start(r['prefix']['origin'][1:4])
    rows = []
    for t in r['trace']:
        rows.extend(learner.observe(t['encoder'],t['issued'][1:4],t['readout'],t['blend'],
                                    t['effect']['n'],eye.observe(t['obs']).get('track')))
    return sorted(rows,key=lambda v:v['i'])


def train():
    fit = model.Stream(np.zeros(18))
    files = set()
    for g in range(4):
        path = SOURCE/f'part-{g}.json.gz'
        files.add(path)
        for r in json.load(gzip.open(path)):
            if r['role']=='online' and r['offer']<8:
                stream(r,fit)
    return fit.online,files


def contacts(r,rows,landings):
    for j,h in enumerate(landings):
        target = (h['t']+.5)*30
        obs = next((x for x in rows if abs(x['at']-target)<=1.),None)
        if obs:
            pitch = float(np.degrees(np.arcsin(h['normal'][1])))
            yield dict(obs,contact=j+1,physical=pitch,ms=(target-obs['i'])*1000/30)


def score(rows,field='target'):
    def error(x,k):
        return abs(x['pred'][k]-x[field])
    if not rows:
        return dict(n=0)
    err = {k:mean(error(x,k) for x in rows) for k in rows[0]['pred']}
    gain = {}
    for k in ('hold','frozen','reset','cold'):
        a = [sum(error(x,k)-error(x,'online') for x in rows if x['room']==g) for g in range(4)]
        keep = [x for x in rows if x['room']!=a.index(max(a))]
        denom = sum(error(x,k) for x in keep)
        gain[k] = dict(rooms=a,fraction=(sum(a)-max(a))/denom if denom else None)
    return dict(n=len(rows),mae=err,gain=gain)


def evaluate(root,weights,roles):
    parent = root/'results.json'
    data = json.loads(parent.read_text())
    files = {parent,*map(Path,data['pins'])}
    by = {k:dict(rows=[],hits=[],missing=0) for k in roles}
    for g in range(4):
        raw = json.load(gzip.open(root/f'part-{g}.json.gz'))
        for k in roles:
            learner = model.Stream(weights)
            d = by[k]
            for r in [r for r in raw if r['role']==k and r['offer']<8]:
                seq = stream(r,learner)
                rows = [dict(x,seed=r['seed'],offer=r['offer'],room=g,edge=r['end']=='edge') for x in seq]
                d['rows'].extend(rows)
                d['missing'] += len(learner.pending)
                record = next(q for q in data['groups'][k] if q['seed']==r['seed'])
                d['hits'].extend(contacts(r,rows,record['recovery']['blade']['landings']))
    for k,v in by.items():
        rows = v['rows']
        v['stats'] = dict(all=score(rows),first=score([x for x in rows if not x['offer']]),
                          later=score([x for x in rows if x['offer']]),near=score([x for x in rows if x['near']]),
                          edge=score([x for x in rows if x['edge']]),hit=score(v['hits'],'physical'),
                          close=score([x for x in v['hits'] if x['near']],'physical'))
        for name in ('near','hit','close'):
            s = v['stats'][name]
            print(k,name,s['n'],[round(z,3) for z in s['mae'].values()],round(s['gain']['hold']['fraction'],3))
    return by,files


def main():
    start = process_time()
    fit,files = train()
    weights = fit.weights()
    print('Training',fit.n)
    (ROOT/'fit.json').write_text(json.dumps(dict(n=fit.n,weights=weights.tolist()),allow_nan=False)+'\n')
    panels = {}
    for root,roles in [(REFERENCE,['balanced']),(PLAY,['track','reverse','startup'])]:
        stats,items = evaluate(root,weights,roles)
        panels.update(stats)
        files.update(items)
    files.update([Path(__file__),Path(model.__file__),Path(edge_track.__file__),ROOT/'PROTOCOL.md',ROOT/'fit.json'])
    result = dict(panels=panels,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
