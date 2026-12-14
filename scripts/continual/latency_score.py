"""CL023. Equal-weight nominal and delayed trials, paired within arrival."""
import json
import numpy as np
from .latency_transfer import ROOT,DATA,read,digest,s


def models(archive):
    p = {k:v[:133] for k,v in archive.items() if k!='paid'}
    wins = archive['paid'][:133,0,0,0]
    assert wins.sum()==89
    variants = {'full':s.train(**p)}
    for k, mask in (('wins',wins),('faults',~wins)):
        variants[k] = s.train(**{name:v[mask] for name,v in p.items()})
    variants['wrong'] = s.train(**(p | dict(encoder=np.roll(p['encoder'],1,axis=1))))
    x = s.inputs(p['q'],p['prev'],p['ref'],p['command'][:,0])
    y = p['encoder'][:,0]-p['q']
    variants['ordinary'] = np.stack([np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
                                     for a,b in zip(x.transpose(1,0,2),y.T,strict=True)])
    return variants


def classify(weights,q,prev,ref,command,following):
    estimates = {k:s.infer(w,q,prev,ref,command,following) for k,w in weights.items()}
    gap = following-q-.5*(q-prev)
    estimates['simple'] = int(np.linalg.norm(gap)<np.linalg.norm(gap-.5*(5.2/60)*command))
    return estimates


def panel(weights,rows,q,prev,ref,command,encoder,paid):
    n = len(rows)
    assert encoder.shape == (n,2,5) and paid.shape==(n,2,2)
    fast = np.array([r['fast'] for r in rows])
    truth = np.tile([0,1],(n,1))
    choices = dict(stock=np.zeros_like(truth),early=np.ones_like(truth),informed=truth)
    predictions = [[classify(weights,q[i],prev[i],ref[i],command[i],obs)
                    for obs in encoder[i]] for i in range(n)]
    for k in predictions[0][0]:
        choices[k] = np.array([[v[k] for v in trial] for trial in predictions])
    scores = {}
    for role,pred in choices.items():
        success = np.take_along_axis(paid,pred[:,:,None],axis=2)[:,:,0]
        a = success.astype(int)-paid[:,:,0].astype(int)
        scores[role] = dict(total=int(success.sum()),fast=int(success[fast].sum()),
                            correct=int((pred==truth).sum()),errors=(pred!=truth).sum(0).tolist(),
                            accuracy=float((pred==truth).mean()),wins=success.sum(0).tolist(),
                            saved=(a>0).sum(0).tolist(),displaced=(a<0).sum(0).tolist(),
                            retained=int((success[:,0]&paid[:,0,0]).sum()))
    rec = scores['full']
    recognize = rec['accuracy']>=.85 and all(rec['accuracy']-scores[k]['accuracy']>=.05
                                              for k in ('simple','wrong'))
    beat = lambda roles: all(rec['total']>scores[k]['total'] for k in roles)
    return dict(n=n,fast=int(fast.sum()), scores=scores,recognize=recognize,
                useful=beat(('stock','early','simple','wrong')), holds=beat(('ordinary',)),
                both=beat(('wins','faults')), predictions=predictions)


def report():
    old,new = read(s.c.ROOT/'cases.json'),read(ROOT/'cases.json')
    for file,h in {**old['pins'],**new['pins']}.items():
        assert digest(file)==h
    assert not {r['launch'] for r in old['rows']}&{r['launch'] for r in new['rows']}
    with np.load(s.c.DATA) as d:
        weights = models(d)
        np.testing.assert_array_equal(weights['full'],read(s.c.ROOT/'results.json')['weights'])
        earlier = panel(weights,old['rows'][133:],d['q'][133:],d['prev'][133:],d['ref'][133:],
                        d['command'][133:,0],d['encoder'][133:,[0,2]],d['paid'][133:,:,0,:])
    with np.load(DATA) as d:
        later = panel(weights,new['rows'],**dict(d))
    passed = {k:earlier[k] and later[k] for k in ('recognize','useful','holds','both')}
    return dict(earlier=earlier,later=later,passed=passed)


if __name__=='__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['passed'])
    for p in ('earlier','later'):
        print(p,result[p]['fast'])
        for k,v in result[p]['scores'].items():
            print(k, round(100*v['accuracy'],1), v['wins'], v['total'],v['fast'], v['saved'],v['displaced'])
