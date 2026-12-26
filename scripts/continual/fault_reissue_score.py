"""CL1509. Direct wins at a shared cue after prior wins and losses."""
from pathlib import Path
import json
from time import process_time

from . import fault_reissue as experiment
from .fault_reissue import ROOT,ARMS,cost,source,bench,previous


def describe(rows):
    if not rows:
        return {}
    summary = cost.prior.report(rows,ARMS)
    choices = {k:sum(r['arms'][k]['first'] is not None for r in rows) for k in ARMS}
    return dict(n=len(rows),read=sum(r['read'] is not None for r in rows),changed=choices,stats=summary)


def analyze(rows):
    exposed = [r for r in rows if r['game'] or r['leg']]
    groups = dict(all=rows,exposed=exposed,
                  loss=[r for r in exposed if r['leg']==0],
                  win=[r for r in exposed if r['leg']==1],
                  switch=[r for r in rows if r['leg']==0 and r['game'] in (3,9)],
                  middle=[r for r in rows if 3<=r['game']<9])
    dossier = {k:describe(v) for k,v in groups.items()}
    s = dossier['exposed']['stats']
    criteria = dict(trimmed=all(s['carry']['against'][k]['trimmed']>0 for k in ARMS[1:]),
                    direct=all(dossier[k]['stats']['carry']['against']['omit']['net']>0 for k in ('loss','win')),
                    motion=all(s['carry']['measured'][m]<=s[k]['measured'][m]
                               for m in ('turns','jerk_speed') for k in ARMS[1:]))
    return dossier,criteria


def main():
    files = {Path(__file__),Path(experiment.__file__),Path(cost.prior.__file__),source.ROOT/'results.json'}
    games = bench.base._read(experiment.INPUT)['games']
    scores = json.loads((source.ROOT/'results.json').read_text())['stats']['carry']['scores']
    assert [g['returns'] for g in games]==scores
    keys = [(i,j) for i,g in enumerate(games) for j in range(min(2,len(g['requests'])))]
    rows = []
    total = 0.
    for i in range(4):
        path = ROOT/f'case-{i}.json'
        data = json.loads(path.read_text())
        assert all(cost.prior.digest(p)==h for p,h in data['pins'].items())
        files.add(path)
        files.update(map(Path,data['pins']))
        total += data['cpu']
        rows.extend(data['rows'])
    rows.sort(key=lambda r:(r['game'],r['leg']))
    assert keys==[(r['game'],r['leg']) for r in rows]
    for r in rows:
        i,j = r['game'],r['leg']
        g = games[i]
        assert r['id']==g['points'][0]['card']['id']
        assert r['arms']['carry']['legal']==(j<scores[i])
        assert r['read']==g['requests'][j]['revision']['impact']
        if r['read'] is None:
            assert r['arms']['carry']==r['arms']['omit']==r['arms']['latest']
    groups,gates = analyze(rows)
    doc = dict(groups=groups,checks=gates,cpu=total+process_time(),pins=previous.practice.pins(files))
    with (ROOT/'results.json').open('x') as out:
        json.dump(doc,out,allow_nan=False,indent=2)
        out.write('\n')
    for name,d in groups.items():
        print(name,d['n'],d['read'],d['changed'],[d['stats'][k]['legal'] for k in ARMS])
    print(gates,doc['cpu'])


if __name__=='__main__':
    main()
