"""CL1568. Learn bounded rate changes from first rising images. Offline practice."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import return_view as view, paired_lift_prefix as src, flight_balance as ref
from . import flight_exchange as switch, stopping_room as brake, response_preload_feedback as more
from .flight_exchange import law, fork

ROOT = Path('artifacts/cl1568_return_motion')
PRIOR = view.ROOT/'results.json'
CENTERS = np.array([4., 1., -2., -5.])
N = 9
WIDTH = len(CENTERS)*N
MODES = ('original','transfer','blind','reversed','linear','online','opposite','initial')


def basis(h, gap, response, origin, location):
    """Features at a single command decision. No planner or physics in the readout."""
    b = np.clip((np.asarray(response)-.55)/.35, -1.5, 1.5)
    o = np.asarray(origin)/14.
    v = np.clip(np.asarray(location)/2, -1.5, 1.5)
    weight = np.exp(-.5*((CENTERS-h)/1.55)**2)
    z = np.clip((gap-1.4)/.7, -1.5, 1.5)
    common = np.stack(np.broadcast_arrays(np.ones_like(v),v,np.abs(v),v*z,z), axis=-1)
    local = np.stack(np.broadcast_arrays(v[:,None]*b,b,o,np.array([-1.,0.,1.])), axis=-1)
    return weight, np.concatenate([np.broadcast_to(common[:,None,:], (*local.shape[:2],5)),local],axis=2)


def policy(w, state):
    weight, x = state
    y = np.einsum('i,bij->bj',weight,w.reshape(-1,len(CENTERS),N))
    return np.clip(np.einsum('bj,bkj->bk',y,x), -3., 3.)


def batches(files, screen):
    if screen:
        for g in range(4):
            part = switch.ROOT/f'part-{g}.json.gz'
            files.append(part)
            rows = json.loads(gzip.decompress(part.read_bytes()))['rows']
            for panel in switch.PANELS:
                subset = [r for r in rows if r['player']=='zero' and r['history']==panel]
                yield panel,subset,switch.active.path(g,panel,'zero')
    else:
        files.extend([src.PREFIX,more.PREFIX])
        data = dict(json.loads(src.PREFIX.read_bytes())['panels'], CL1519=json.loads(more.PREFIX.read_bytes()))
        for panel, history in data.items():
            for g in range(4):
                subset = [r for r in history['rows'] if r['group']==g]
                p = more.job.path(g,'base') if panel=='CL1519' else ROOT.parent/f'{panel.lower()}_release_learning/online-{g}.json.gz'
                yield panel,subset,p


def examples(files, screen=False):
    base, follow = json.loads(ref.BASE.read_text()), json.loads(ref.FOLLOW.read_text())['w']
    weights = json.loads(PRIOR.read_text())['weights']['rise']
    for panel,batch,path in batches(files,screen):
        files.append(path)
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        marks = [view.frames(r) for r in rows]
        cues = [view.example(r['seed'],m) for r,(m,_) in zip(rows,marks,strict=True)]
        view.forecast(cues,weights,'rise')
        for r,z,cue,(_,start) in zip(batch,rows,cues,marks,strict=True):
            assert r['seed']==z['seed']
            tr = z['trace'][16:]
            tape = np.array(r['tape'] if screen else r['commands'][0])
            origin = tape[0,1:4]
            np.testing.assert_array_equal(tape, np.array([t['issued'] for t in tr])/ref.STEP)
            lo, hi = r['start'],r['stop']
            event = cue['stages'].get('rise')
            cut = hi
            loc, gap = np.zeros(len(MODES)), 0.
            if event is not None:
                p = event['predictions']
                loc = np.array([0.,p['frozen'],0.,-p['frozen'],p['linear'],p['online'],p['reverse'],p['frozen']])
                gap = event['x'][-1]
                index = next(j for j,t in enumerate(tr) if t['obs']['now']>=start+event['read']/1000-1.e-8)
                assert lo<=index and abs(tr[index]['obs']['now']-start-event['read']/1000)<1.e-8
                cut = min(hi,index)
            steps = []
            for t in tr[cut:hi]:
                c = t['choice']
                if c is None:
                    raise ValueError('Missing command')
                steps.append((ref.prepare(t,c['body'],base,follow),c['originalH'],c['body']))
            yield dict(r=r, panel=panel, screen=screen, cut=cut, tape=tape, origin=origin,
                       steps=steps, gap=gap, loc=loc, initial=z['local_body'],
                       deadline=(r['params'][107]+hi)/30)


def commands(ex, w, roles):
    pos, tape, cut, stop = ex['origin'], ex['tape'], ex['cut'], ex['r']['stop']
    out = np.broadcast_to(tape,(len(w),*tape.shape)).astype(float,copy=True)
    if cut >= stop:
        return out
    u = out[:,cut-1,1:4]-pos
    v = u-(out[:,cut-2,1:4]-pos)
    loc = ex['loc'][roles]
    for i,(spec,h,body) in enumerate(ex['steps'],cut):
        responses = np.where((roles==7)[:,None],ex['initial'],body)
        x = basis(h,ex['gap'],responses,pos,loc)
        bias = policy(w,x)
        d = ref.advance(spec,u,v,bias)
        y = (u+brake.safe(d,u,pos) if ex['screen'] else
             np.clip(pos+np.clip(u+d,-34,34),-34,34)-pos)
        out[:,i,1:4] = y+pos
        v,u = y-u,y
    out[:,stop:,1:4] = (u+pos)[:,None,:]
    return out


def evaluate(sim, ex, u, spin=0):
    p = np.array(ex['r']['params'])
    p[-4] += spin
    setting = law.calibration(ex['panel'] if ex['screen'] else 'constant',p[109],2.,0.)
    return sim(p,u,setting)


def count(h,end,mm=45):
    v,z,_,time = np.moveaxis(h[:,1:,:4],-1,0)
    return np.cumprod((v>.05)&(z>=mm/1000)&(time<end),axis=1).sum(1)


def check(sim,ex):
    x = commands(ex,np.zeros((1,WIDTH)),np.array([0]))
    np.testing.assert_array_equal(x[0],ex['tape'],err_msg=str(ex['r']['seed']))
    h = evaluate(sim,ex,x)[0]
    actual = h[h[:,3]>0,:5]
    r = ex['r']
    expected = r['expected'] if ex['screen'] else r['checks'][0]
    np.testing.assert_allclose(actual,np.asarray(expected).reshape(-1,5),rtol=0,atol=1.e-7)


def rewards(ex,u,flights):
    n = count(flights,ex['deadline'])
    v,z,d,t = np.moveaxis(flights[:,1:4,:4],-1,0)
    margin = (t>0)*((.4 + np.clip((z-.045)/.04,-.8,.9))+.15*np.clip(v/.20,-1,1)-.5*(d/.076)**2)
    r = ex['r']
    effort = np.diff(u[:,r['start']-2:r['stop'],1:4],n=2,axis=1)
    variation = np.mean(effort**2,axis=(1,2))
    value = (2.5*n + 1.2*(n>=2) + .4*margin[:,0]+(n>0)*margin[:,1]+.5*(n>1)*margin[:,2]
             -1.6*np.maximum(0,n[0]-n)-.03*variation)
    return value,n


def train(sim, examples):
    rng = np.random.default_rng(156800)
    center = best = np.zeros(WIDTH)
    sigma = np.full(WIDTH,1.1)
    history = []
    batch = 52
    for i in range(38):
        w = center + sigma*rng.standard_normal((batch,WIDTH))
        w[0],w[1],w[2] = 0.,best,center
        values = []
        for ex in examples:
            if ex['cut'] >= ex['r']['stop']:
                continue
            u = commands(ex,w,np.ones(batch,dtype=int))
            values.append(rewards(ex,u,evaluate(sim,ex,u)))
        score = np.mean([v for v,n in values],axis=0)
        hits = np.sum([n for v,n in values],axis=0)
        elite = np.argsort(-score,kind='stable')[:9]
        center = .3*center+.7*w[elite].mean(0)
        sigma = np.maximum(.13,.6*sigma+.4*w[elite].std(0))
        best = w[elite[0]].copy()
        history.append(dict(epoch=i, ref=int(hits[0]), hits=int(hits[elite[0]]),
                     best=float(score[elite[0]]), start=float(score[0])))
        if i%5==0:
            print(history[-1],ref.job.cpu(),flush=True)
    return best,history


def sources():
    return [Path(__file__),ROOT/'PROTOCOL.md',PRIOR,ref.BASE,ref.FOLLOW,
            fork.sim.CPP,fork.CONTACT,*(Path(mod.__file__) for mod in
            (view,view.lens,ref,ref.job,brake,src,more,switch,switch.active,law,fork))]


def main():
    files = sources()
    rows = list(examples(files))
    assert len(rows)==56
    with law.runtime(fork) as sim:
        for ex in rows:
            check(sim,ex)
        w,history = train(sim,rows)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(w=w.tolist(),progress=history,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
