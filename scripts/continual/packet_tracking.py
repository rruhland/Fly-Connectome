"""CL1573. Match first-shot readiness before crediting retained experience."""
from copy import deepcopy
import json
from math import exp
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_radius_practice as history
from .packet_radius_practice import rule, source, cal, archive, EXTRA

ROOT = Path('artifacts/cl1573_packet_tracking')
LOCK = '28e3b965cfe98e438837cba0ee394aca8f23a1ec15b6ae56c956aaed90202e54'


class Tracker:
    def __init__(self, learn_fit=True, learn_width=True):
        self.fit = cal.Calibration()
        self.learn_fit = learn_fit
        self.learn_width = learn_width
        self.log_width = 0.

    def radius(self):
        return exp(self.log_width)

    def observe(self, sample, label):
        if sample is None or label is None:
            return
        if self.learn_width:
            outside = rule.distance(self.fit.predict(sample), label) > self.radius()
            self.log_width += .1*(outside-.1)
        if self.learn_fit:
            self.fit.add(sample, label)


def decide(model, old, sample):
    radius = model.radius()
    distance = rule.distance(old, model.fit.predict(sample)) if sample is not None else None
    ready = radius is not None and distance is not None
    return dict(ready=ready, use=ready and distance>radius, radius=radius, distance=distance)


def schedule(panel, games, practice, cases):
    updating = dict(carry=Tracker(), online=deepcopy(practice), width=Tracker(learn_fit=False),
                    forecast=Tracker(learn_width=False), rank_carry=rule.Model())
    unit = Tracker()
    for i,j,f,v,sample,label in source.examples(games):
        if j==0:
            updating.update(reset=Tracker(), rank_reset=rule.Model())
        if v['length']<=4:
            old = f+v['gain']*(v['weight']*np.array(v['delta']))
            decisions = {k:decide(m,old,sample) for k,m in
                         dict(unit=unit, frozen=practice, **updating).items()}
            decisions.update(rolling=dict(ready=True,use=False), raw=dict(ready=True,use=True))
            case = cases.pop((panel,i,j))
            assert decisions['rank_carry']['use']==case['scores']['cold']['selected']
            outcomes = {k:[w[2] if d['use'] else w[0] for w in case['wins']]
                        for k,d in decisions.items()}
            yield dict(panel=panel, game=i, leg=j, id=case['id'], decisions=decisions, wins=outcomes)
        for model in updating.values():
            model.observe(sample,label)


def compare(rows, name, ref):
    changed = [r for r in rows if r['decisions'][name]['use'] != r['decisions'][ref]['use']]
    def score(fn):
        gains, losses = [], []
        for r in changed:
            a,b = [bool(fn(r['wins'][k])) for k in (name,ref)]
            if a!=b:
                (gains if a else losses).append([r[k] for k in ('panel','game','leg','id')])
        return dict(gains=gains, losses=losses)
    return dict(changed=len(changed), nominal=score(lambda x:x[0]), stable=score(all))


def summarize(rows):
    result = {}
    for name in rows[0]['decisions']:
        first = {}
        for r in rows:
            if r['decisions'][name]['use']:
                first.setdefault((r['panel'],r['game']), r)
        result[name] = dict(available=sum(r['decisions'][name]['ready'] for r in rows),
            switches=sum(r['decisions'][name]['use'] for r in rows),
            nominal=sum(r['wins'][name][0] for r in rows),
            stable=sum(all(r['wins'][name]) for r in rows), first=len(first),
            first_gain=sum(r['wins'][name][0]-r['wins']['rolling'][0] for r in first.values()),
            vs={k:compare(rows,name,k) for k in ('rolling','unit','reset','frozen')})
    return result


def main():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==LOCK
    paths = {k:archive.DATA/v for k,v in {**source.PANELS,**EXTRA}.items()}
    origin = rule.ROOT/'results.json'
    files = [Path(__file__), protocol, origin, *paths.values(),
             *[Path(m.__file__) for m in (history,rule,source,cal,archive,cal.cam)]]
    data = archive.read(origin)
    assert rule.MODES[0]=='rolling' and rule.MODES[2]=='raw' and tuple(data['roles'])==rule.MODES
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    cases = {(r['panel'],r['game'],r['leg']):r for r in data['rows']}
    practice = Tracker()
    for *_,sample,label in source.examples(archive.read(paths.pop(486))['games']):
        practice.observe(sample,label)
    assert practice.fit.n==93
    rows = [r for k,p in paths.items() for r in schedule(k,archive.read(p)['games'],practice,cases)]
    assert not cases and len(rows)==73
    stats = {k:summarize([r for r in rows if (r['panel'] in EXTRA)==x])
             for k,x in [('development',False),('transfer',True)]}
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(stats=stats,rows=rows,pins=pins,radius=practice.radius(),cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as out:
        json.dump(result,out,allow_nan=False)
        out.write('\n')
    for group,d in stats.items():
        for name,r in d.items():
            print(group,name,*list(r.values())[:-1])
    print(result['cpu'])


if __name__=='__main__':
    main()
