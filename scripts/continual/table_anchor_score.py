"""CL219. Select only from public history and count native returns after a task change."""
from pathlib import Path
from time import process_time
import numpy as np
from . import table_anchor as study,mapping_drop_score as measure
from .table_anchor import ROOT,first,prior,base,link,_read,_write,digest


def evidence(a,model,peak,limits):
    n = base.N
    _,choices = first.decide(a['q'][:,:,0,:n+1].reshape(-1,n+1,5),a['ref'].reshape(-1,5),
                a['public'][:,:,0,:n].reshape(-1,n,5),limits,model,peak)
    return {k:v.reshape(-1,3) for k,v in choices.items()}


def select(choices,i,g,paid,reading,ready,blind):
    nearest = np.argmin(abs(link.HOME+(ready-link.HOME)/np.array(link.GAINS)-reading))
    carried = int(choices['diverse'][i,g])
    flip = {0:0,1:2,2:1}[g]
    result = {k:int(v[i,g]) for k,v in choices.items()}
    return dict(**result,nominal=0,known=int(nearest),wins=carried if paid else 0,
                faults=0 if paid else carried,switched=int(choices['diverse'][i,flip]),
                during=3 if blind else 0)


def probe(a,j,g,first,after):
    def outcome(h):
        y = a['outcome'][j,g,h]
        return [bool(y[0]),bool(y.all())]
    return dict(retain=outcome(first),overwrite=outcome(after),original=outcome(0))


def case(idx,group,a,choices,files,reader,z,ready):
    panel,k = divmod(idx,12)
    slot,i,g = study.design(panel,k)
    pos = k%8
    path = ROOT/f'frame-{idx}.npz'
    files.add(path)
    with np.load(path) as f:
        amount = prior.moves(prior.banks(z,panel,pos),reader,f['rgb'],z['table'][panel,pos,0,3])[0]['six']
    rec = []
    for h in range(4):
        if h==3 and not rec[0]['inferred']:
            break
        path = ROOT/f'{idx}-{h}.json.gz'
        files.add(path)
        d = _read(path)
        t = d['trial']
        assert t['view']=='wrist' and t['seed']==study.SEED+idx and d['amount']==amount
        assert all(t['physics'][key]==v for key,v in study.PROFILES[i].items())
        assert t['ticks']==len(d['history'])==len(d['public'])==len(t['actions'])
        assert t['ticks']==prior.CAP or t['reason']
        assert d['initial']==h%3 and d['final_choice']==(rec[0]['inferred'] if h==3 else h)
        assert abs(np.array(t['actions'])).max()<=.8 and abs(np.array(d['public'])).max()<=.8
        if rec:
            assert rec[0]['history'][0]==d['history'][0] and t['events'][0]==rec[0]['trial']['events'][0]
        rec.append(d)
    src,j = group[k],group[(k+12)%len(group)]
    assert a['launch'][src]!=a['launch'][j]
    paid = bool(a['outcome'][src,g,0,0])
    reading = base.STEP*np.rint(rec[0]['history'][0][0][4]/base.STEP)
    selected = select(choices,src,g,paid,reading,ready,rec[0]['inferred'])
    keep = selected['diverse']
    after = rec[keep]['inferred']
    return dict(index=idx,scale=g,profile=i,table=int(a['launch'][src]),paid=paid,
                revisit=int(a['launch'][j]),probe=probe(a,j,g,keep,after),write=after,
                options=[dict(**measure.metrics(d),correction=d['final_choice']) for d in rec],
                chosen=selected)


def summarize(rows):
    def evaluate(k):
        trials = [r['options'][r['chosen'][k]] for r in rows]
        nominal = [r['options'][0] for r in rows]
        drift = np.array([v['drift'] for v in trials])
        rise = [v['rise'] for v in trials if v['rise'] is not None]
        return dict(n=len(rows),awards=len(rise),rise=float(np.median(rise)) if rise else None,
                    correct=sum(t['correction']==r['scale'] for r,t in zip(rows,trials)),
                    drift=float(np.median(drift)),better=int((drift<[v['drift'] for v in nominal]).sum()),
                    flights=sum(v['flights'] for v in trials),active=sum(v['alive'] for v in trials),
                    added=sum(v['alive'] and not u['alive'] for u,v in zip(nominal,trials)),
                    lost=sum(u['alive'] and not v['alive'] for u,v in zip(nominal,trials)),
                    missing=sum(v['missing'] for v in trials),ticks=sum(v['ticks'] for v in trials))
    def compare(k):
        outcomes = np.asarray([r['probe'][k] for r in rows],int)
        keep = np.asarray([r['probe']['retain'] for r in rows],int)
        return dict(count=outcomes.sum(0).tolist(),added=(outcomes>keep).sum(0).tolist(),
                    lost=(outcomes<keep).sum(0).tolist())
    stats = {k:evaluate(k) for k in rows[0]['chosen']}
    probe = {k:compare(k) for k in rows[0]['probe']}
    return dict(stats=stats,probe=probe,successes=sum(r['paid'] for r in rows))


def report():
    start = process_time()
    a,_,_,_,_,files = first.source.load()
    model,peak,extra = base.models()
    files.update(extra)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),Path(measure.__file__),
                  Path(measure.previous.__file__)])
    z,reader = prior.load(files)
    with np.load(first.source.ROOT/'trials-0.npz') as f:
        choices = evidence(a,model,peak,f['limits'])
    cpu = 0.
    count = 0
    for slot in range(4):
        path = ROOT/f'run-{slot}.json'
        files.add(path)
        meta = _read(path)
        assert all(digest(k)==v for k,v in meta['pins'].items())
        cpu += meta['cpu']
        count += len(meta['summary'])
    groups = [first.grid.first(a['launch'],ix) for ix in (range(61,116),range(61))]
    rows = [case(i,groups[i//12],a,choices,files,reader,z,meta['ready']) for i in range(24)]
    assert count==sum(len(r['options']) for r in rows)
    assert len({r['table'] for r in rows})==24
    results = {}
    for name,selector in [('A',lambda r:r['index']<8),('B',lambda r:12<=r['index']<20),
                           ('changed',lambda r:r['scale']!=0),('sham',lambda r:r['scale']==0),
                           ('low',lambda r:r['scale']==1),('high',lambda r:r['scale']==2)]:
        results[name] = summarize(list(filter(selector,rows)))
    def gate(group):
        s = results[group]['stats']
        diff = s['diverse']['active']-s['nominal']['active']
        return diff>=0 if group=='sham' else diff>=2 and s['diverse']['drift']+10<=s['nominal']['drift']
    return dict(passed=all(gate(k) for k in ('A','B','sham')),rows=rows,results=results,
                cpu=cpu+process_time()-start,branches=count,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    rec = report()
    _write(ROOT/'results.json',rec)
    print(rec['passed'],rec['cpu'],rec['branches'])
    for k,v in rec['results'].items():
        print(k,v['successes'],v['probe'])
        for h in ('nominal','diverse','peak','known','during','switched'):
            p = v['stats'][h]
            print(h,p['correct'],round(p['drift'],1),p['active'],p['flights'])
