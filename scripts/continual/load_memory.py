"""CL047. Match public experience to earlier practice sessions."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import load_score as s
from .payload import read, digest, base

ROOT = Path('artifacts/cl047_load_memory')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','pooled','reset','wins','faults','encoder','reward','informed','cold',*s.ACTIONS)


def features(encoder,ref):
    step = 2*np.pi/4096
    lag = ref-np.rint(encoder/step)*step
    x = np.concatenate((lag,np.diff(lag,axis=-2),abs(lag)),axis=-2)
    return x.reshape(*x.shape[:-2],-1)


class Experience:
    def __init__(self,x,awards):
        self.prob = (1.+awards.sum(1))/(awards.shape[1]+2.)
        self.pick = self.prob.argmax(1)
        self.common = int(awards.sum((0,1)).argmax())
        assert x.shape[:-1]==awards.shape and len(x)==2
        v = x.reshape(-1,x.shape[-1])
        self.mean = v.mean(0)
        self.scale = np.maximum(.002,v.std(0))
        z = (v-self.mean)/self.scale
        y = np.repeat([-1.,1.],len(z)//2)
        self.coef = np.linalg.solve(z.T@z+10.*np.eye(z.shape[1]),z.T@y)

    def evidence(self,reading,action,win):
        motor = float(np.clip(((reading-self.mean)/self.scale)@self.coef,-1.,1.))
        p = self.prob[:,action]
        ll = np.log(p if win else 1.-p)
        return motor,float(ll[1]-ll[0])


def schedule(launch):
    order = list(dict.fromkeys(launch))
    assert len(order)==33
    ids = np.array([order.index(k) for k in launch])
    assert np.all(np.diff(ids)>=0)
    return np.searchsorted([8,25],ids,side='right')


def play(model,x,awards,launch,role,labels=None):
    """Only the informed control can access live practice-session labels."""
    if role!='informed':
        assert labels is None
    state = 0.
    count = np.ones((2,len(s.ACTIONS)))
    actions,belief,observations = [],[],[]
    for i,key in enumerate(launch):
        if role=='reset' and (not i or key!=launch[i-1]):
            state = 0.
        if role in s.ACTIONS:
            action = s.ACTIONS.index(role)
        elif role=='cold':
            action = int((count[1]/count.sum(0)).argmax())
        elif role=='informed':
            action = model.pick[labels[i]]
        elif role=='pooled' or not state:
            action = model.common
        else:
            action = model.pick[int(state>0.)]
        actions.append(int(action))
        belief.append(state)
        win = bool(awards[i,action])
        motor,reward = model.evidence(x[i,action],action,win)
        observations.append([motor,reward])
        count[int(win),action] += 1
        if role in ('carry','reset','wins','faults','encoder','reward'):
            if role=='wins' and not win or role=='faults' and win:
                continue
            state = .5*state+(motor if role!='reward' else 0.)+(reward if role!='encoder' else 0.)
    return np.array(actions),np.array(belief),np.array(observations)


def evaluate(model,x,win,paired,launch,reverse):
    block = schedule(launch)
    labels = (block%2)^int(reverse)
    ii = np.arange(len(block))
    cues,awards = x[labels,ii],win[labels,ii]
    stable = paired[labels,ii]
    methods = {}
    for role in ROLES:
        actions,states,evidence = play(model,cues,awards,launch,role,labels if role=='informed' else None)
        legal,passed = awards[ii,actions],stable[ii,actions]
        def summary(ids):
            return dict(n=len(ids),legal=int(legal[ids].sum()),paired=int(passed[ids].sum()))
        stages = []
        for j in range(3):
            ids = ii[block==j]
            stages.append(dict(first=summary(ids[:1]),first5=summary(ids[:5]),
                               later=summary(ids[5:]),all=summary(ids)))
        def recognition(scores):
            correct = (2*labels-1)*scores>0
            return dict(correct=int(correct.sum()),ties=int((scores==0).sum()),
                        incorrect=int((~correct&(scores!=0)).sum()))
        result = dict(total=summary(ii),blocks=stages,actions=actions.tolist(),
                      legal=legal.tolist(),paired=passed.tolist())
        if role in ('carry','wins','faults','encoder','reward','reset'):
            result.update(belief=states.tolist(),evidence=evidence.tolist(),
                          before=recognition(states),single=recognition(evidence[:,0]))
        methods[role] = result
    carry = np.array(methods['carry']['paired'])
    for m in methods.values():
        other = np.array(m['paired'])
        m['carry_gains'] = ii[carry&~other].tolist()
        m['carry_losses'] = ii[other&~carry].tolist()
    return dict(methods=methods,labels=labels.tolist(),block=block.tolist(),
                available=int(stable[:,model.pick].any(1).sum()))


def grade(streams):
    methods = [s['methods'] for s in streams]
    total = {k:{stat:sum(m[k]['total'][stat] for m in methods)
                for stat in ('legal','paired')} for k in ROLES}
    best = max(s.ACTIONS,key=lambda k:(total[k]['paired'],total[k]['legal']))
    ceiling = sum(d['available'] for d in streams)
    room = ceiling>=total[best]['paired']+3
    c = total['carry']
    passes = (room and c['paired']>=total[best]['paired']+3 and c['legal']>=total[best]['legal']
              and all(c['paired']>=total[k]['paired']+2 for k in ('cold','reset','wins','faults'))
              and all(m['carry']['total']['paired']>m[k]['total']['paired']
                      for m in methods for k in ('pooled','reset'))
              and sum(m['carry']['blocks'][2]['all']['paired']-
                      m['pooled']['blocks'][2]['all']['paired'] for m in methods)>=0)
    return dict(total=total,best=best,ceiling=ceiling,room=room,advance=passes)


def report():
    cases = [s.load(i)[0] for i in (2,3)]
    rows = read(base.ROOT/'cases.json')['rows']
    for key in ('launch','prefix'):
        assert not {r[key] for r in rows[:61]}&{r[key] for r in rows[61:]}
    launch = [r['launch'] for r in rows[:61]]
    x = np.stack([features(v['encoder'],v['ref']) for v in cases])
    y,p = [np.stack([v[k] for v in cases]) for k in ('win','stress')]
    model = Experience(x[:,s.OTHER],y[:,s.OTHER])
    streams = [evaluate(model,x[:,s.RAPID],y[:,s.RAPID],p[:,s.RAPID].all(-1),launch,r)
               for r in (False,True)]
    pins = {str(f):digest(f) for f in (Path(__file__),PLAN,Path(s.__file__),
                       base.ROOT/'cases.json',s.ROOT/'2.json',s.ROOT/'3.json')}
    return dict(**grade(streams),streams=streams,pick=model.pick.tolist(),
                common=model.common,launch=launch,pins=pins)


if __name__=='__main__':
    start = process_time()
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(process_time()-start,out['best'],out['ceiling'],out['room'],out['advance'])
    for role,result in out['total'].items():
        print(role,result,[(g['methods'][role]['total']['paired'],
              g['methods'][role].get('before')) for g in out['streams']])
    for g in out['streams']:
        m = g['methods']['carry']
        print(m['single'],m['blocks'])
