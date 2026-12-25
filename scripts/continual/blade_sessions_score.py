"""CL1052. Reconstruct the visual memories and check the startup measurements."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

from . import blade_sessions as run,variable_setup_score as parent
from .blade_sessions import ROOT,ROLES,SCHEDULE,SIDE,clocks,source,blades,base,sim
from .variable_setup_score import control,full,load,base as score


def verify(g):
    adapter = SimpleNamespace(base=source.base,study=run.study,path=run.path)
    with patch.multiple(parent,run=adapter,ROLES=ROLES,SCHEDULE=SCHEDULE,SIDE=SIDE):
        return parent.verify(g)


def startup(rows):
    first = rows[0]
    q = [t['encoder'] for t in first['warm']]
    wrist = clocks.fit.estimate(q,first['wrist_marks'])
    age = base.clock.prior.infer(base.clock.coordinates(q),first['calibration'])
    response = blades.prior.identify(q,first['calibration'],age)
    for r in rows:
        assert r['delay_ms']==age and r['wrist_ms']==wrist and r['start_response']==response
        if not r['offer']:
            assert all(r[k]==first[k] for k in ('warm','idle','prefix','wrist_marks','calibration','cue'))
        else:
            assert r['wrist_marks'] is None and r['calibration'] is None
    return dict(wrist=wrist,external=age,response=response)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(clocks.__file__).with_suffix('.cjs'),
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
             (run,source,base,clocks,blades,clocks.fit,run.play,parent,control,score)]}
    for m in (source,clocks,blades):
        old = load(m.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    traces,data,starts = {},[],[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            rows = sim.play.read(run.path(g))
            starts.append(startup(rows))
            traces.update({(r['role'],r['seed']):r for r in rows})
            with patch.object(control,'SCHEDULE',SCHEDULE):
                data.extend(control.diagnose([r for r in rows if r['role']=='nearest'],
                                             {r['seed']:r for r in groups['nearest']}))
    assert all(len(v)==40 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    score.match(groups,traces,ROLES)
    result = score.contrast(groups,waits,holds,ROLES)
    admitted,blocks = {},{}
    for k,v in groups.items():
        admitted[k] = parent.classify([r for r in traces.values() if r['role']==k],{r['seed']:r for r in v})
        blocks[k] = [full.summary([r for r in v if r['offer']//2==i]) for i in range(5)]
    c = result['checks']['shadow']
    c['preparation'] = len(result['prep']['nearest']['flags'])<=len(result['prep']['shadow']['flags'])
    result.update(blocks=blocks,admitted=admitted,starts=starts,data=data,diagnostic=control.summary(data))
    score.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(c,result['cpu'],result['diagnostic']['all'],admitted)
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses']) for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
