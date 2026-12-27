"""CL1776. Keep human-countable contacts separate from powered-lift awards."""
import json
from pathlib import Path
from statistics import median

from . import landing_play as play
from .landing_exchange import ROOT,pair,src

NAMES = ('contacts','height','up','powers','margin')
LIMITS = (None,None,0.,.05,.075)


def grade(r):
    end = next((t['obs']['now'] for t in r['trace'] if t['stopped']),float('inf'))
    a = [c for c in r['contacts'][1:] if c['time']<end]
    counts = {}
    for key,speed in zip(NAMES,LIMITS,strict=True):
        n = 0
        for c in a:
            if key!='contacts' and c['rise']<.045:
                break
            if speed is not None and c['speed']<=speed:
                break
            n += 1
        counts[key] = n
    return dict(counts=counts,evidence=[[1000*c['speed'],1000*c['rise']] for c in a])


def summary(rows):
    out = {}
    for k in play.MODES:
        a = [r[k]['counts'] for r in rows]
        out[k] = {key:dict(total=sum(r[key] for r in a),median=median(r[key] for r in a),
                           depth=[sum(r[key]>=j for r in a) for j in (1,2,3,4,8)])
                  for key in NAMES}
    return out


def main():
    files = [ROOT/'VISIBLE.md',Path(__file__),Path(play.__file__)]
    rows = []
    for start in range(0,24,4):
        path = play.ROOT/f'check-{start}.json.gz'
        files.append(path)
        for item in pair.read(path)['rows']:
            i = item['seed']-play.FIRST
            row = dict(seed=item['seed'],level=item['level'])
            for k in play.MODES:
                path = play.ROOT/f'{k}-{i}.json.gz'
                files.append(path)
                r, = pair.read(path)
                row[k] = grade(r)
                assert row[k]['counts']['powers']==item[k]['hits']
            rows.append(row)
    stats = {name:summary([r for r in rows if level is None or r['level']==level])
             for name,level in [('all',None),('weak',.62),('lively',.78)]}
    d = dict(rows=rows,stats=stats,pins=src.pins(files),cpu=pair.cpu())
    with (ROOT/'visible.json').open('x') as f:
        json.dump(d,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
