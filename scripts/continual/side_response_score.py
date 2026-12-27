"""CL1797. Separate camera identification and substitution sensitivity."""
from collections import Counter
from pathlib import Path
import json
from time import process_time

from . import side_response as fit, side_realism as scene, side_realism_score as prior
from .side_response import ROOT


def main():
    start = process_time()
    files = [Path(__file__),Path(prior.__file__),Path(scene.__file__)]
    rows = {c:{k:[] for k in (*fit.ROLES,'local')} for c in scene.SCENES}
    total = 0.
    for i in scene.CASES:
        source = ROOT/f'trial-{i}.json'
        proof = ROOT/f'audit-{i}.json'
        d = json.loads(source.read_bytes())
        assert d['i']==i
        files.extend((source,proof))
        for pins in (d['pins'],json.loads(proof.read_bytes())):
            assert all(scene.digest(k)==v for k,v in pins.items())
        total += d['cpu']
        for j,r in enumerate(d['records']):
            for c,bank in r['cameras'].items():
                for k,out in rows[c].items():
                    a = prior.evaluate(d['seed'],j,r,c,k)
                    b = bank['genuine'][k]
                    assert all(v[k]['n']==b['n'] and v[k]['area']==b['area'] and
                               v[k].get('p')==b.get('p') for v in bank.values())
                    out.append(dict(a,n=b['n'],power=b.get('p'),lessons=b.get('lessons')))
    stats = {}
    for c,roles in rows.items():
        stats[c] = {}
        for role,group in roles.items():
            r = stats[c][role] = prior.report(group)
            primary = [g for g in group if g['frame']==1 and g['seed']-178401 in scene.LOSSES]
            r['settings'] = dict(Counter(str(x['power']) for x in primary))
            print(c,role,r['primary']['correct'],r['primary']['substitutions'],
                  r['adjacent']['substitutions'],r['passive'],r['settings'])
    aggregate = {}
    for role in (*fit.ROLES,'local'):
        selected = [s[role] for s in stats.values()]
        aggregate[role] = dict(correct=sum(x['primary']['correct'] for x in selected),
              false=sum(sum(x['drops']['substitutions'].values()) for x in selected),
              all_pass=all(x['passive'] for x in selected))
    a = aggregate['online']
    advance = a['all_pass'] and all(a['correct']>aggregate[k]['correct'] and
          a['false']<=aggregate[k]['false'] for k in ('linear','display'))
    report = dict(advance=advance,aggregate=aggregate,cameras=stats,pins=scene.pins(files),
                  cpu=total+process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        f.write(json.dumps(report,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
