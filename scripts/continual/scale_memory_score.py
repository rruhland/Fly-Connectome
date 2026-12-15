"""CL209. Compare prequential actions and isolated evidence at hidden scale switches."""
from pathlib import Path
from time import process_time
import numpy as np
from . import scale_memory as learner,scale_memory_trials as trial,diverse_practice as practice
from .scale_memory_trials import ROOT,link,digest,_read,_write

FIXED = ('nominal','lower','higher','minus','plus')
SIMPLE = ('last','average','peak','cap','stock','reset')
ROLES = FIXED+SIMPLE+('carry','wins','faults','oracle')


def load():
    d,b,q,p,r,arm,shift,files = practice.prior.samples()
    parts = []
    cpu = 0.
    for i in range(4):
        path = ROOT/f'trials-{i}.npz'
        meta = path.with_suffix('.json')
        checked = _read(meta)
        assert all(digest(f)==v for f,v in checked['pins'].items())
        files.update([path,meta])
        cpu += checked['cpu']
        with np.load(path) as z:
            parts.append(dict(z))
    limits = parts[0]['limits']
    assert all(np.array_equal(part['limits'],limits) for part in parts)
    a = {k:np.concatenate([part[k] for part in parts]) for k in parts[0] if k!='limits'}
    ix = np.argsort(a['index'])
    a = {k:v[ix] for k,v in a.items()}
    np.testing.assert_array_equal(a['index'],np.r_[0:61,148:203])
    assert not set(a['launch'][:61])&set(a['launch'][61:])
    ids = np.flatnonzero((d['panel']==0)&~np.isin(d['launch'],a['launch']))
    diverse = np.arange(len(d['launch']))%9
    models = dict(cap=None,stock=practice.practice(q,r,diverse*0,ids),varied=practice.practice(q,r,diverse,ids))
    peak = float(np.quantile(learner.peak(q[ids,diverse[ids],:9]),.95))
    signals = evidence(models,peak,a,limits)
    files.update([Path(__file__),ROOT/'PROTOCOL.md'])
    files.update(Path(o.__file__) for o in (learner,link,trial,practice,practice.prior,practice.skill))
    return a,signals,peak,ids,cpu,files


def evidence(models,peak,a,limits):
    q = a['q']
    prefix = q.shape[:3]
    ref = np.repeat(a['ref'][:,:,None],prefix[-1],axis=2)
    result = {}
    for k,model in models.items():
        value = learner.likelihood(model,q.reshape(-1,9,5),ref.reshape(-1,5),
                                   a['public'].reshape(-1,8,5),limits)
        result[k] = value.reshape(*prefix,3)
    result['peak'] = np.argmin(abs(learner.peak(q)[...,None]-peak/learner.GAINS),axis=-1)
    return result


def blocks(launch):
    unique = list(dict.fromkeys(launch))
    assert len(unique)==1+np.sum(launch[1:]!=launch[:-1])
    return np.array([3*unique.index(k)//len(unique) for k in launch])


def play(role,ix,launch,y,signals,scale,block):
    player = learner.Tracker(role)
    choices = []
    probe = []
    for j,(i,g) in enumerate(zip(ix,scale,strict=True)):
        if role=='reset' and j and launch[j-1]!=launch[j]:
            player.reset()
        action = FIXED.index(role) if role in FIXED else g if role=='oracle' else player.choice()
        choices.append(action)
        if role in FIXED or role=='oracle':
            continue
        won = y[i,g,action,0]
        player.observe({k:v[i,g,action] for k,v in signals.items()},won)
        if role=='carry' and j+1<len(ix) and launch[j]!=launch[j+1]:
            h,m = ix[j+1],scale[j+1]
            changed = player.choice()
            delta = int(y[h,m,changed,0])-int(y[h,m,action,0])
            probe.append([int(won),int(g==m),int(action!=changed),delta])
    choices = np.asarray(choices)
    next_action = FIXED.index(role) if role in FIXED else 0 if role=='oracle' else player.choice()
    paid = y[ix,scale,choices]
    legal,stable = paid[:,0],paid.all(1)
    def stats(mask):
        return [int(mask.sum()),int((legal&mask).sum()),int((stable&mask).sum()),int(((choices==scale)&mask).sum())]
    groups = []
    for g in range(3):
        k = np.flatnonzero(block==g)
        groups.append(dict(first=stats(np.isin(np.arange(len(ix)),k[:1])),
                           five=stats(np.isin(np.arange(len(ix)),k[:5])),all=stats(block==g)))
    return dict(actions=choices.tolist(),blocks=groups,legal=legal.tolist(),stable=stable.tolist(),
                revisit=int(y[ix,0,next_action,0].sum()),next_action=int(next_action),probe=probe)


def panel(ix,a,signals):
    launch = a['launch'][ix]
    block = blocks(launch)
    streams = []
    for order in ((1,2,1),(2,1,2),(0,0,0)):
        scale = np.array(order)[block]
        streams.append({k:play(k,ix,launch,a['outcome'],signals,scale,block) for k in ROLES})
    def column(role,key):
        return np.array([s[role][key] for s in streams[:2]],bool)
    def compare(role):
        y,z = column(role,'legal'),column(role,'stable')
        m,n = column('carry','legal'),column('carry','stable')
        impact = m.astype(int)-y.astype(int)
        top = max(0,max(impact[:,launch==v].sum() for v in set(launch)))
        return dict(legal=int(y.sum()),stable=int(z.sum()),gain=int((m&~y).sum()),loss=int((y&~m).sum()),
                    drop_best=int(impact.sum()-top),pass_control=bool(impact.sum()>top and n.sum()>=z.sum()),
                    sham=int(sum(streams[2][role]['legal'])),return_probe=[s[role]['revisit'] for s in streams[:2]])
    totals = {k:compare(k) for k in ROLES}
    sham = totals['carry']['sham']>=totals['nominal']['sham']
    passed = {name:all(totals[k]['pass_control'] for k in roles)
              for name,roles in [('fixed',FIXED),('simple',SIMPLE)]}
    return dict(n=len(ix),launch=launch.tolist(),block=block.tolist(),totals=totals,streams=streams,sham=sham,**passed)


def report():
    start = process_time()
    a,signals,peak,ids,cpu,files = load()
    groups = [panel(ix,a,signals) for ix in (np.arange(61,116),np.arange(61))]
    return dict(groups=groups,advance=all(g['fixed'] and g['simple'] and g['sham'] for g in groups),
                peak=peak,prior=ids.tolist(),n=int(a['outcome'][...,0].size+2*a['outcome'][...,0].sum()),
                cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['n'],r['peak'],len(r['prior']),r['cpu'])
    for g in r['groups']:
        print(g['fixed'],g['simple'],g['sham'])
        for k,v in g['totals'].items():
            print(k,*[v[x] for x in ('legal','stable','gain','loss','drop_best','sham','return_probe')])
        for s in g['streams'][:2]:
            print(s['carry']['blocks'])
            z = np.array(s['carry']['probe'])
            print([(len(a),a[:,2].sum().item(),a[:,3].sum().item()) for a in [z[z[:,0]==j] for j in (0,1)]])
