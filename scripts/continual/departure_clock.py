"""CL818. Matched public departure-speed clocks from prior simulated movement."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import tool_update as prior

ROOT=Path('artifacts/cl818_departure_clock')
ROLES=('departure','table','rotatedTool','advance')
SCRIPT='departure_clock'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    return prior.generate(g,ROLES,SCRIPT,path)


def check(r,a):
    # Compare both physical encounters before the public correction. The
    # later rise is part of the evolving state, so exclude it here.
    for x,y in zip(r['contacts'][:2],a['contacts'][:2],strict=True):
        assert {k:v for k,v in x.items() if k!='rise'}=={k:v for k,v in y.items() if k!='rise'}
    observed=None
    for x,y in zip(r['trace'],a['trace'],strict=True):
        cue=x['effect']['cue']
        if cue:
            original=y['effect']['cue']
            assert original and cue['rawTime']==original['time']
            assert x['i']>=cue['index']-15+1
            observed=dict(i=x['i'],**cue)
            break
        assert x['issued']==y['issued'] and x['measured']==y['measured']
    if observed and observed['n']==1 and len(a['contacts'])>=3:
        target=a['contacts'][2]['time']
        observed.update(before=1000*(observed['rawTime']-.5-target),
                        corrected=1000*(observed['time']-.5-target))
    return dict(cue=observed)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,[2,1,3,0])))
