"""Reconstruct optical history at each cue and compare complete paired games."""
from collections import Counter
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import optical_action as job, table_queue_score as earlier


def history(games):
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    shift = job.sensing.source.engine.load_shift()
    prev = None
    rows = []
    counts = Counter()
    for i,g in enumerate(games):
        obs = [r for p in g['points'] for r in p['obs']]
        ends = np.cumsum([len(p['obs']) for p in g['points']])
        for j,r in enumerate(g['requests']):
            item = r['revision']
            if prev is not None:
                raw = prev.pop('packet')
                m = job.sensing.observe(arm,shift,raw) if len(raw)>=4 else None
                assert m==item['impact']
                if m:
                    side = ('stock' if prev['group']==0 else 'medium')
                    counts[side+'_'+('win' if prev['earned'] else 'loss')] += 1
                    prev.update(ratio=m['ratio'],read=m['read'],correct=int(m['ratio']<sum(job.COEFFICIENTS)/2)==prev['group'])
                else:
                    counts['missing'] += 1
            else:
                assert item['impact'] is None
            t = r['tick']
            next_cue = g['requests'][j+1]['tick'] if j+1<len(g['requests']) else len(obs)
            end = min(int(ends[ends>t][0]),next_cue,t+60)
            prev = dict(game=i,stroke=j,group=int(job.LEVELS[i]>25),
                        packet=[(x,q) for _,x,q,_ in obs[t:end]],earned=j<g['returns'],
                        selected=item['selected'],probability=item['probability'],tick=t)
            rows.append(prev)
    prev.pop('packet')
    return dict(rows=rows,updates=dict(counts),agreements=sum(r.get('correct',False) for r in rows),
                measurements=sum('ratio' in r for r in rows),choices=sum(r['selected'] for r in rows))


def shared(g,h):
    assert g['points'][0]['card']==h['points'][0]['card']
    index = 0
    for p,q in zip(g['points'],h['points']):
        for obs,alt,u,v in zip(p['obs'],q['obs'],p['actions'],q['actions']):
            assert obs==alt
            if u!=v:
                j = max(j for j,r in enumerate(g['requests']) if r['tick']<=index)
                assert g['requests'][j]['tick']==h['requests'][j]['tick']
                return dict(tick=index,stroke=j,left=j<g['returns'],right=j<h['returns'])
            index += 1
        assert p['actions']==q['actions']
    assert g['returns']==h['returns'] and len(g['points'])==len(h['points'])


def passes(stats,comparisons):
    a,b = stats['carry'],stats['original']
    return (all(r['without_best']>0 for r in comparisons.values())
            and all(a['zeros']<=stats[k]['zeros'] for k in ('original','alternative'))
            and sum(a['scores'][3:9])>sum(b['scores'][3:9])
            and sum(a['scores'][10:])>=sum(b['scores'][10:]))


def main():
    files = earlier.sources()|{Path(__file__),Path(job.__file__),Path(earlier.__file__)}
    stats,inputs,proof = {},{},{}
    cpu = 0.
    for i,role in enumerate(job.ROLES):
        games,cost = earlier.read(job.ROOT,role,i,files,len(job.LEVELS))
        cpu += cost
        s = earlier.notes(games,[0]*len(games))
        assert s['ids']==[r['id'] for r in earlier._read(job.bench.prior.DECK)['deck']['assessment'][:len(job.LEVELS)]]
        s['phases'] = [sum(s['scores'][a:b]) for a,b in [(0,3),(3,9),(9,12)]]
        inputs[role] = games
        stats[role] = s
        d = proof[role] = history(games)
        print(role,s['phases'],s['median'],s['zeros'],d['measurements'],d['agreements'],d['updates'])
    contacts = {k:[shared(g,h) for g,h in zip(inputs['carry'],inputs[k],strict=True)] for k in job.ROLES[1:]}
    differences = {k:earlier.compare(stats['carry'],v) for k,v in stats.items() if k!='carry'}
    print(differences,flush=True)
    assert not (job.ROOT/'results.json').exists()
    earlier.save(job.ROOT,files,cpu+process_time(),stats=stats,histories=proof,comparisons=differences,
                 first_changes=contacts,passed=passes(stats,differences))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
