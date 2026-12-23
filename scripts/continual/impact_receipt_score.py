"""CL719. Reissue from saved histories and compare all changed outcomes."""
from hashlib import sha256
import json
import numpy as np
from . import impact_receipt as study, exposure_score as base

ROOT, ROLES = study.ROOT, study.ROLES


def compare(online, other):
    for x,y in zip(online['trace'],other['trace'],strict=True):
        assert x['obs']==y['obs'] and x['measured']==y['measured']
        if x['issued']!=y['issued']:
            assert x['effect']['n']>0
            return x['i']
    assert online['contacts']==other['contacts']
    return None


def summarize(rows):
    s = base.summarize(rows)
    s['changed'] = sum(r['diff'] is not None for r in rows)
    s['events'] = sum(len(r['labels']) for r in rows)
    for column in ('fits', 'live_fits', 'clipped', 'live_clipped'):
        s[column] = sum(r[column] for r in rows)
    s['end'] = [r['end'] for r in rows]
    for k, label, limit in ((1,'height_error',160.),(2,'radius',76.)):
        def cost(r,i):
            if i>=len(r['contacts']):
                return limit
            return abs(r['contacts'][i][k]-(limit if k==1 else 0.))
        s[label] = float(np.mean([cost(r,i) for i in range(1,4) for r in rows]))
    return s


def analyze(records):
    groups = {k:[r for r in records if r['role']==k] for k in ROLES}
    scores = {k:summarize(rows) for k, rows in groups.items()}
    effects = {}
    for k in ROLES[1:]:
        def pairs(role):
            return np.array([r['active'][1:3]==[True,True] for r in groups[role]],int)
        gain = pairs('online')-pairs(k)
        effects[k] = dict(wins=int(sum(gain>0)),losses=int(sum(gain<0)),delta=int(gain.sum()),
                          without_best=int(gain.sum()-gain.reshape(-1,2).sum(axis=1).max()))
    a,b = scores['online'], scores['clock']
    keep = (all(effects[k]['delta']>=2 and effects[k]['without_best']>0 for k in ('frozen','reverse'))
            and a['active'][1]>=b['active'][1] and a['all_active']>=b['all_active'] and not a['early'])
    return dict(scores=scores,effects=effects,keep=keep,trials=records)


def main():
    paths = [ROOT/f'case-{i}.json.gz' for i in range(4)]
    records = []
    with study.play.engine('impact_receipt') as step:
        for index,p in enumerate(paths):
            group = study.play.read(p)
            assert [(r['flex'],r['role']) for r in group]==[(f,k) for f in (False,True) for k in ROLES]
            for row in group:
                assert row['seed']==71901+index and row['mode']==('moved' if index%2 else 'fast')
                base.check(row,step)
                r = base.evaluate(row)
                r['diff'] = compare(group[len(ROLES) if r['flex'] else 0],row)
                r['labels'] = []
                r.update(fits=0, live_fits=0, clipped=0, live_clipped=0)
                previous = None
                for t in row['trace']:
                    if 'effect' not in t:
                        continue
                    effect = t['effect']
                    request = effect['request']
                    if request and request!=previous:
                        # Last fit persists between optical updates. Count revisions
                        # once. Only a live deadline can affect the current query.
                        live = not t['stopped'] and t['i']/30+.5 < request['time']+2/60
                        r['fits']+=1
                        r['clipped']+=int(request['capped'])
                        r['live_fits']+=int(live)
                        r['live_clipped']+=int(live and request['capped'])
                    previous = request
                    if effect['label']:
                        e = effect['label']
                        assert 0<e['index'] and e['index']+1<=t['i']+15
                        r['labels'].append(dict(**e,slope=effect['slope']))
                records.append(r)
    out = analyze(records)
    out['digests'] = {str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    for k,s in out['scores'].items():
        print(k, s['active'], {f:s[f] for f in ('pair','all_active','best','changed','events',
              'fits','live_fits','clipped','live_clipped','height_error','radius','misses','early','near_end')})
    print(out['keep'],out['effects'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
