"""CL212. Replay chosen first-return actions and audit earlier skill after transfer."""
from pathlib import Path
from time import process_time
import numpy as np
from . import heading_context as previous,opening_angle as player,local_motion as local,diverse_practice as body
from .heading_context import source,DOSES,_read,_write,digest

ROOT = Path('artifacts/cl212_opening_angle')
ROLES = ('original','wide','optical','global','local','online','wins','faults')


def load():
    d,proof = source.load()
    status = source.ROOT/'results.json'
    assert proof==_read(status)
    files = {status,Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(o.__file__) for o in (previous,source,player,local,body,body.prior,body.skill,
                                            previous.s.model))
    heading = {}
    for slot in range(4):
        record = source.ROOT/f'packet-{slot}.json'
        files.add(record)
        for row in _read(record)['rows']:
            heading[row['launch']] = [previous.heading(v['packets']) for v in row['obs']]
    d['heading'] = np.stack([heading[k] for k in d['launch']])
    observed = []
    for g,panel,s,n,j,k in d['index']:
        cap = source.optical.new if g else source.optical.old
        path = cap.source(panel,s,n)
        files.add(path)
        w = _read(path)['points'][j]['windows'][k]
        observed.append([tick[key][:5] for key in ('q','ref') for tick in (w['pre'][-1],w['ticks'][0])])
    d['sensor'] = np.array(observed).transpose(1,0,2)
    with np.load(source.optical.old.ROOT/'cuts-0.npz') as z:
        limits = z['limits']
    files.add(source.optical.old.ROOT/'cuts-0.npz')
    return d,limits,files


def fit(d,train,test,limits,bank):
    _,b,q,_,ref,arm,_,_ = bank
    ids = np.flatnonzero(~np.isin(b['launch'],d['launch'][test])&(bank[0]['panel']==0))
    assert not set(d['launch'][test])&set(d['launch'][train])
    m = local.Memory('local')
    actions = np.arange(len(q))%9
    m.update(q[ids,actions[ids]],ref[ids,actions[ids]])
    glob = body.practice(q,ref,actions,ids)
    models = dict(local=m,global_model=glob)
    f = d['forecast']
    x = {k:player.inputs(f,player.face_signal(v,arm,f,*d['sensor'],d['u'][:,0],limits))
         for k,v in models.items()}
    x['global'] = x.pop('global_model')
    x['optical'] = player.inputs(f,np.zeros(len(f)))
    return x,len(ids)


def attempt(d,x,train,test,role):
    h = player.Heading()
    for i in train:
        for a in range(3):
            h.observe(x[i],DOSES[a],d['heading'][i,a])
    def choices(ids):
        return [DOSES.index(h.read(x[i])[1]) for i in ids]
    early = choices(train)
    initial = d['outcome'][train,0,early]
    actions,forecasts,updates = [],[],[]
    for i in test:
        pred,amount = h.read(x[i])
        a = 0 if role=='original' else int(d['wide'][i]) if role=='wide' else DOSES.index(amount)
        actions.append(a)
        forecasts.append(pred)
        win = d['outcome'][i,0,a]
        if role=='online' or (role=='wins' and win) or (role=='faults' and not win):
            h.observe(x[i],DOSES[a],d['heading'][i,a])
            updates.append(int(np.isfinite(d['heading'][i,a])))
    after = d['outcome'][train,0,choices(train)]
    ref = d['outcome'][test,:,d['wide'][test]]
    earned = d['outcome'][test,:,actions]
    z = d['heading'][test,0]
    ok = np.isfinite(z)
    error = np.asarray(forecasts)-z
    def counts(u,v):
        return dict(n=int(u.sum()),gain=d['launch'][test[u&~v]].tolist(),loss=d['launch'][test[~u&v]].tolist())
    return dict(median=float(np.nanmedian(abs(error))),mae=float(np.nanmean(abs(error))),visible=int(ok.sum()),
                correct=int(((np.sign(forecasts)==np.sign(z))&ok).sum()),
                legal=counts(earned[:,0],ref[:,0]),stable=counts(earned.all(1),ref.all(1)),
                old_lost=int((initial&~after).sum()),old_gain=int((~initial&after).sum()),
                first=int(earned[:5,0].sum()),writes=sum(updates),actions=actions,forecasts=forecasts)


def report():
    start = process_time()
    d,limits,files = load()
    bank = body.prior.samples()
    files.update(bank[-1])
    panels = []
    for g in (0,1):
        test = np.flatnonzero(d['index'][:,0]==g)
        train = np.flatnonzero(d['index'][:,0]!=g)
        x,n = fit(d,train,test,limits,bank)
        scores = {k:attempt(d,x.get(k,x['local']),train,test,k) for k in ROLES}
        panels.append(dict(practice=len(train),body_practice=n,n=len(test),scores=scores))
    def improves(s):
        return s['local']['legal']['n']>s['wide']['legal']['n'] and s['local']['stable']['n']>=s['wide']['stable']['n']
    def learning(s):
        return s['online']['legal']['n']>s['local']['legal']['n'] and s['online']['old_lost']<=1
    total = {k:sum(p['scores'][k]['legal']['n'] for p in panels) for k in ROLES}
    return dict(panels=panels,total=total,online=all(learning(p['scores']) for p in panels),
                advance=all(improves(p['scores']) for p in panels) and total['local']>total['optical'],
                cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['online'],r['cpu'])
    for v in r['panels']:
        print(v['body_practice'],v['n'])
        for k,s in v['scores'].items():
            print(k,s['legal'],s['stable']['n'],round(s['mae'],3),s['correct'],s['visible'],s['old_lost'])
