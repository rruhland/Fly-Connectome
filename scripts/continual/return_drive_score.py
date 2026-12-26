"""CL1385. Screen the learned transition against matched controls."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import return_drive as fit, rebound_lesson as observe
from .return_drive import ROOT,MODEL,base,body
from . import speed_loss as source

ORDER = ('hold','carry','neutral','wrong','early')


def short():
    packets = {r['seed']:r for r in source.packets()}
    for g in range(4):
        prior = .62
        for z in source.run.play.sim.play.read(source.run.ROOT/'online'/f'part-{g}.json.gz')[:8]:
            if z['seed'] in packets:
                yield dict(packets[z['seed']],memory=prior,delta=0.)
            lesson = observe.observe(z['detections'],[(s['obs']['now'],s['encoder']) for s in z['trace']])
            prior = observe.update(prior,lesson)


def measure(test,r,w,original):
    case = r,np.array(r['params']),.55,r['time'],r['update'],0.
    cue = r['memory']
    priors = np.array([.62,cue,.62,1.24-cue,.62])
    u = fit.act(np.tile(w,(len(ORDER),1)),case,priors,True)
    # First comparator holds pitch after expiry like the CL1379 replay.
    u[0] = source.actions(r,fit.W)[0]
    if original:
        end = r['lock']+r['ticks']
        np.testing.assert_array_equal(u[0,:end],r['commands'][0][:end])
    o = case[1][110:115]
    assert abs(u-o).max()<=34 and abs(u).max()<=34
    v = np.diff(u,axis=1,prepend=np.broadcast_to(o,(len(u),1,5)))
    assert abs(v).max()<=8
    costs = fit.costs(u,case)
    out = test(case[1],u)
    return dict(seed=r['seed'],room=r['group'],offer=r['offer'],prior=cue,
                runs=source.power(out).tolist(),costs=costs.tolist(),hits=out[:,:4].tolist())


def main():
    t = process_time()
    data = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,data['pins'])}
    panels = {}
    with ExitStack() as stack:
        tests = {source.DELTA[k]:v for k,v in source.plants(stack).items()}
        for name,batch in [('changed',json.loads(base.DATA.read_text())['rows']),('short',short())]:
            rows = [measure(tests[r['delta']],r,np.array(data['w']),name=='changed')
                    for r in batch if 'params' in r]
            assert len(rows)==31 and set(data['training']).isdisjoint(r['seed'] for r in rows)
            s = source.counts([r['runs'] for r in rows])
            s['costs'] = np.mean([r['costs'] for r in rows],0).tolist()
            panels[name] = dict(rows=rows,stats=s)
            print(name,s['hits'],s['pairs'],s['gains'],s['losses'],np.round(s['costs'],2))
    result = dict(order=ORDER,panels=panels,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
