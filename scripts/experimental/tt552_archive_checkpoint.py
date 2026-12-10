"""Preserve the rejected TT552 fit and every scored independent prediction."""

from . import tt552_continuation_value as value
from .tt4_transfer_trial import _hash,_write,_read


def save():
    p=value.check()
    z=_read(value.GATE)
    if z['go_to_native'] or value.MODEL.exists():
        raise ValueError('This only archives the physically unqualified fit')
    N=value.stock(p['stock'],'even')
    E=value.stock(p['external_ordinary'],'windows')
    A=value.randomized(p['practice'])
    groups=sorted(set(r['group'] for r in N))
    folds=[];rows=[];pred={k:[] for k in ('TD','MC','mean')}
    def screen(hold,v):
        W,mc,mean=v
        a=[]
        for q in hold:
            seen=dict(TD=value.predict(W,q['state']),MC=value.predict(mc,q['state']),mean=mean)
            a.append(dict(**q,predicted=seen))
        return a
    for i in range(6):
        H=set(groups[i::6])
        train=[r for r in N if r['group'] not in H]
        test=[r for r in N if r['group'] in H]
        theta=value.feval(train)
        result=screen(test,theta)
        folds.append(dict(fold=i,held_release=sorted(H),values=theta[0].tolist(),mc=theta[1].tolist(),
                          mean=theta[2],scored=result))
        rows.extend(result)
        for k in pred:pred[k].extend(q['predicted'][k] for q in result)
    full=value.feval(N)
    external=screen(E,full)
    external_metric=value.metrics(external,{k:[r['predicted'][k] for r in external] for k in pred})
    cross=value.metrics(rows,pred)
    if cross!=z['cross_release'] or external_metric!=z['external']:
        raise ValueError('Audit does not reproduce the locked calibration exactly')
    model=value.learn(N,A,full[0])
    choices=[dict(id=r['group'],leg=r['leg'],td=value.act(model,'TD',r['state']),mc=value.act(model,'MC',r['state']))
             for r in E]
    if choices!=z['screen']:
        raise ValueError('Audit does not reproduce the locked direct choices')
    out=dict(protocol=_hash(value.PLAN),gate=_hash(value.GATE),admitted=False,not_deployable=True,
             discount=value.GAMMA,stock_td=full[0].tolist(),stock_mc=full[1].tolist(),stock_mean=full[2],
             heads=model,folds=folds,external_actual=external,
             distinct_parent_releases=dict(stock=len(groups),archive_state_screen=len(set(q['group'] for q in E)),
                                           random_practice=len(set(q['group'] for q in A))))
    _write(value.ROOT/'rejected-fit.json',out)
    print(out['distinct_parent_releases'],'released-out and external predictions verified',flush=True)
    return out


if __name__=='__main__':save()
