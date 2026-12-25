"""CL1013. Score every CL1012 flight recall, including unchanged actions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

from . import repeat_lesson as run, recalled_lesson_score as old
from .repeat_lesson import ROOT,source
from .recalled_lesson_score import ROLES,base,full,sim,load


def verify(g):
    with run.study():
        return old.verify(g)


def delay(groups):
    out = {}
    for failed in (False,True):
        for immediate in (False,True):
            rows = [i for i,r in enumerate(groups['removed'])
                    if r['failed']==failed and (r['seed']==r['source']+1)==immediate]
            name = ('failure' if failed else 'success')+('_next' if immediate else '_later')
            out[name] = {k:full.summary([v[i] for i in rows]) for k,v in groups.items()} if rows else None
    return out


def main():
    begin = process_time()
    parts = [ROOT/f'part-{g}.json.gz' for g in range(4)]
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(old.__file__),*parts}
    for parent in (old,source):
        raw = load(parent.ROOT/'results.json',files)
        files.update(map(Path,raw['pins']))
    factual = {r['seed']:r for r in raw['groups']['nearest']}
    groups = {k:[] for k in ROLES}
    holds,traces,cpu = [],{},0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for m,h in records:
                m['failed'] = not full.counts(factual[m['source']])['pair']
                groups['nearest'].append(factual[m['seed']])
                groups['removed'].append(m)
                holds.append(h)
            for p in (source.path(g),parts[g]):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ROLES})
    selected = [r['seed'] for r in groups['nearest']]
    assert selected==[i for i,r in factual.items() if r['cue']['method']=='flight']
    holds.extend(h for h in raw['holds'] if h['role']=='nearest' and h['seed'] in selected)
    base.match(groups,traces,ROLES)
    result = old.grade(groups,holds)
    result['delay'] = delay(groups)
    base.save(ROOT,files,result,groups,{},holds,cpu+process_time()-begin)
    print(result['flags'],result['cpu'])
    for key in ('all','failure','success'):
        v = result[key]
        print(key,v['checks'],v['changed'],v['reused'],v['omit'],v['changes']['pair'])
        print([(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses']) for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
