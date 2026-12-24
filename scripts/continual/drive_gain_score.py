"""CL828. Verify camera packets, command history, limits and every collision."""
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import drive_gain as study, learned_ready_score as score

sim=study.sim


def load():
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine:
        for g in range(4):
            path=study.path(g)
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            records=iter(sim.play.read(path))
            with study.scene.view(g,20+g):
                for key,level,angle,j in study.cases(g):
                    with study.scene.panel.mount(angle,level):
                        refs={}
                        for role in study.ROLES:
                            r=next(records)
                            assert all(r[k]==v for k,v in key.items())
                            assert (r['role'],r['level'],r['angle'],r['offer'])==(role,level,angle,j)
                            score.audit.verify(r,engine)
                            if level is None:
                                waits[role].append(dict(seed=r['seed'],allowed=any(v['started'] for v in r['trace']),
                                                        wrote=any(any(v['issued']) for v in r['trace'])))
                                continue
                            notes=[v['readout'] for v in r['trace'] if v['readout']]
                            changed=sum(any(w!=[0,.25,.5,.25,0,0,0,0] for w in a['weights']) for a in notes)
                            assert role!='frozen' or changed==0
                            metric=score.panel_score.metrics(r)
                            groups[role].append(dict(metric,group=g,offer=j,updates=changed))
                            refs[role]=r['trace']
                        if refs:
                            for role in study.ROLES:
                                a,b=refs['learn'],refs[role]
                                def first(k):
                                    return next((x['i'] for x,y in zip(a,b,strict=True) if x[k]!=y[k]),None)
                                groups[role][-1].update(command_diff=first('issued'),motion_diff=first('measured'))
            assert next(records,None) is None
    return groups,waits,hashes


def grade(groups,waits):
    scores={k:score.panel_score.summary(rows) for k,rows in groups.items()}
    effects={k:score.comparison(groups['learn'],groups[k]) for k in study.ROLES if k!='learn'}
    tests={}
    for k in ('frozen','empty'):
        e=effects[k]
        tests[k]=(e['net']>=2 and e['triple']>=1 and e['pair_trim']>0 and e['triple_trim']>0
                  and e['pair_losses']<=1 and not e['new_misses'] and
                  score.audit.movement(scores['learn'],scores[k]))
    tests['waits']=not any(r['allowed'] or r['wrote'] for r in waits['learn'])
    return dict(scores=scores,effects=effects,tests=tests,passed=all(tests.values()))


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    result=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,v in result['scores'].items():
        print(k,v['active'],v['pair'],v['triple'],v['all_active'],v['misses'],v['ends'])
    print(result['tests'],'CPU',process_time()-start)
