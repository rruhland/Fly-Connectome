"""CL2091. Verify the +4 handover on ordered public signals through the field controller."""
from pathlib import Path
import sys
import numpy as np

from . import rally_action91_decision as choice
from .rally_action91_decision import ROOT,selection,review,first,trial

OUTPUT=ROOT/'adapter.json'


def verify(agent,game,cases,i):
    agent.begin((-1,1)[i%2])
    ordinary = agent.ordinary
    overhead = dict(game['samples'])
    step,lo,hi = agent.limits
    count=shots=active=accepted=0
    for p in game['points']:
        agent.point()
        window=None
        j=-1
        for obs,old in zip(p['obs'],p['actions'],strict=True):
            receipt,x,q,ref = obs
            q,ref = np.array(q),np.array(ref)
            if window is not None:
                k,n,r,v,goal = window
                q[:5],ref[:5] = v['q'][k],goal
            before=len(ordinary.requests)
            u = agent.step(receipt,x,q,ref,overhead.pop(ordinary.phase,None))
            count+=1
            if len(ordinary.requests)>before:
                j+=1
                r=cases.pop((i,p['point_index'],j),None)
                assert (r is not None)==(agent.active_wide is not None)
                if r is not None:
                    shots+=1
                    v = r['values']['supported']
                    g = v['grades'][0]
                    n = min(r['sample']['n'],len(v['q']))
                    if g['hit'] and g['approach'][0] is not None:
                        n = min(n,(round(480*g['approach'][0])+7)//8)
                    window=(0,n,r,v,ref[:5])
            if window is None:
                if agent.active_wide is None:
                    np.testing.assert_allclose(u,old[:5],rtol=0.,atol=1.e-8)
                continue
            k,n,r,v,goal = window
            if k==4:
                assert agent.active_wide.use==r['decision']['use']
                accepted+=int(agent.active_wide.use)
            np.testing.assert_allclose(u,v['tape'][k],rtol=0.,atol=1.e-8,err_msg=str([i,j,k]))
            active+=1
            goal=np.clip(goal+step*u,lo,hi)
            window=(k+1,n,r,v,goal) if k+1<n else None
        assert window is None
    assert not overhead and agent.samples==game['samples'] and agent.trials==game['trials']
    assert ordinary.requests==game['requests']
    return dict(count=count,shots=shots,active=active,accepted=accepted)


def main():
    from . import rival_stride63 as stride, rival_clock38_trial as library, rival_balance76 as high
    from . import rival_renew71 as source, intercept_games as original
    files = {Path(__file__),ROOT/'ADAPTER.md',Path(choice.__file__),Path(selection.__file__),
             selection.SOURCE,selection.previous.OUTPUT,choice.OUTPUT,*source.update.sources(),
             *(Path(m.__file__) for m in (stride,library,high,source,original,stride.job,stride.live))}
    cases = {tuple(r['sample']['index']):r for r in choice.selected() if r['sample']['panel']=='carry'}
    assert len(cases)==48
    skill=selection.live.load(files)
    prior,_=stride.sample.trained(files)
    arms=library.load(files)
    opening=stride.opening.load(files)
    balance=high.load(files)
    controller=selection.live.extend(high.extend(source.Controller))
    checks=[]
    with original.context(),stride.job.guard.supported():
        a=stride.job.player('original',[])
        a.flight=stride.live.Track(prior,True)
        a.retarget=source.update.Memory(writes=True)
        for i in range(24):
            src = review.FIELD/f'carry-{i}.json.gz'
            files.add(src)
            game=first.history.read(src)['game']
            agent=controller(a,*arms,opening=opening,balance=balance,response='hold',wide_skill=skill)
            checks.append(verify(agent,game,cases,i))
            print(i,checks[-1],flush=True)
    assert not cases
    trial.save(OUTPUT,files,rows=checks)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    main()
