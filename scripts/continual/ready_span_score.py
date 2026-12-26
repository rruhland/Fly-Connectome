"""CL1181. Verify both preparations and separate release accuracy from play."""
from pathlib import Path
from statistics import mean,median
from time import process_time
from unittest.mock import patch
import numpy as np

from . import ready_span as run,launch_play_score as prior
from .ready_span import ROOT,ROLES
from .launch_play_score import old,panel,sim,STEP,opening,base


def check(r,parent):
    before = parent['trace'][-1]
    prep = r['prefix']['prep']
    assert len(prep)==60
    first = panel.reference(r['estimate'],before['issued'],18)
    target = first if r['role']=='wait' else panel.reference(r['estimate'],first,18)
    assert target==r['prefix']['origin']
    previous = np.array(before['issued'])
    for i,t in enumerate(prep):
        q = np.rint(np.array(t['measured'])/STEP)*STEP
        np.testing.assert_allclose(q,t['encoder'],atol=1.e-10,rtol=0)
        delta = np.array(first if i<30 else target)-previous
        longest = max(abs(delta))
        if longest:
            limited = (np.sign(delta)*(previous-q)>=6*STEP) | (longest<=4*STEP)
            previous += STEP*np.floor(delta*np.where(limited,1.,2.)/longest+.5)
        assert previous.tolist()==t['issued']
    assert prep[29]['issued']==first and prep[59]['issued']==target
    u = np.asarray([t['issued'] for t in [before,*prep,*r['trace']]])
    changes = abs(np.diff(u,axis=0))
    assert abs(u).max()<=3 and changes.max()<=8*STEP and changes[:60].max()<=2*STEP
    assert not changes[60].any()
    block = [*prep,r['trace'][0]]
    return dict(measured=old.paired.measure(block,'measured'),issued=old.paired.measure(block,'issued'),
                arrival=max(abs(x-y) for x,y in zip(block[-1]['measured'],target,strict=True)))


def verify(g):
    start = process_time()
    result = prior.replay(g,run,ROLES,check)
    raw = sim.play.read(run.path(g))
    before = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='drive']
    for k in ROLES:
        history = [r for r in raw if r['role']==k]
        a,b = history[0],before[0]
        assert all(a[f]==b[f] for f in ('warm','idle','x','cue','calibration'))
        assert a['prefix']['prep'][:30]==b['prefix']['prep']
        if k=='anchor':
            assert a['trace']==raw[0]['trace']
        for r,s in zip(history,before,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','warm','angle','level','mode','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
            opening.verify_commands(r)
    return (*result,process_time()-start)


def detail(rows):
    errors = []
    for r in rows:
        t, = [t for t in r['trace'] if t['i']==0]
        assert not t['started']
        a = r['contacts'][0] if r['contacts'] else None
        errors.append(dict(seed=r['seed'],tilt=r['angle']+sum(t['encoder']),
                           lateral=a['outgoing'][1] if a else None,second=len(r['contacts'])>=2,
                           moved=r['prefix']['origin']!=r['prefix']['prep'][29]['issued']))
    return dict(n=len(errors),tilt=mean(abs(r['tilt']) for r in errors),
                lateral=median(abs(r['lateral']) for r in errors if r['lateral'] is not None),
                second=sum(r['second'] for r in errors),moved=sum(r['moved'] for r in errors),rows=errors)


def main():
    original = base.save
    def save(root,files,result,groups,waits,holds,cpu):
        start = process_time()
        scores = result['statistics']
        for module,roles in ((run,ROLES),(run.panel,('drive','wide'))):
            rows = [r for g in range(4) for r in sim.play.read(module.path(g)) if r['level'] is not None]
            for k in roles:
                seen = [r for r in rows if r['role']==k]
                assert len(seen)==32 and [r['seed'] for r in seen]==[r['seed'] for r in groups[k]]
                scores[k]['alignment'] = dict(all=detail(seen),cold=detail([r for r in seen if not r['offer']]),
                                              switch=detail([r for r in seen if r['offer'] in (3,6)]))
        for k,c in result['contrasts'].items():
            c['checks']['contacts'] = scores['align']['alignment']['all']['second']>scores[k]['alignment']['all']['second']
            result['passed'][k] = all(c['checks'].values())
        original(root,files,result,groups,waits,holds,cpu+process_time()-start)
    with patch.object(base,'save',save):
        prior.score(run,ROLES,verify,{Path(__file__),Path(prior.diagnostic.__file__)},
                    run.panel,('drive','wide'),'align')


if __name__=='__main__':
    main()
