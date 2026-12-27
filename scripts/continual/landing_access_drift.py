"""CL1694 exploratory. Which side does the first visible rise point to?"""
import gzip
import json
from .landing_access import ROOT, trial


def drift(trace):
    marks = []
    for t in trace:
        if t['choice']:
            marks.extend(s for s in t['obs']['samples'] if s and s['vz']>0)
            e = t['effect']
            if e['n']==1 and e['request'] and e['ratio'] is not None:
                break
    else:
        return None
    if len(marks)<2 or marks[-1]['t']<=marks[0]['t']:
        return None
    return len(marks),(marks[-1]['y']-marks[0]['y'])/(marks[-1]['t']-marks[0]['t'])


def compare():
    axes = json.loads((ROOT/'axes.json').read_bytes())['rows']
    trials = [r for g in range(4) for r in json.loads(gzip.decompress(
              trial.path(g,'signed').read_bytes())) if r['offer']!=8]
    for a,r in zip(axes,trials,strict=True):
        assert a['seed']==r['seed']
        seen = drift(r['trace'])
        if r['level']>.7:
            n = a['start']['n'][0]
            event = a['events'][1+n]
            yield dict(seed=r['seed'],marks=seen[0],vy=seen[1],offset=event[6],
                       outside=event[2]>.076,match=seen[1]*event[6]>0)


if __name__=='__main__':
    rows = list(compare())
    for r in rows:
        print(r['seed'],r['marks'],round(1000*r['vy']),round(1000*r['offset']),r['outside'],r['match'])
    for group in (rows,[r for r in rows if r['outside']]):
        print(sum(r['match'] for r in group),len(group))
