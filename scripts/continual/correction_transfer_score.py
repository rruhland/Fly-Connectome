"""CL233. Rebuild causal updates, then measure independent launch gains."""
from pathlib import Path
from time import process_time
import numpy as np
from . import correction_transfer as trial,path_correction_score as score
from .correction_transfer import ROOT,N,LIVE,job,fit,skill,digest,_read,_write


def online(data,launch,ix):
    y = data['outcome'][ix]
    ids = np.r_[4,N:N+len(LIVE)]
    a = y[:,ids,0]
    stable = y[:,ids].all(2)
    records = {}
    for j,k in enumerate(('frozen',*LIVE)):
        records[k] = dict(legal=score.changes(a,a[:,0],j,launch[ix]),
                          stable=score.changes(stable,stable[:,0],j,launch[ix]),
                          first_five=int(a[:5,j].sum()),
                          writes=0 if not j else int(data['writes'][ix,j-1].sum()),
                          moved=int((np.max(abs(data['u'][ix,ids[j]]-data['u'][ix,4]),axis=(1,2))>1.e-9).sum()))
    frozen = data['meta'][ix,0,2:]+data['change'][ix,1,0]
    for j,k in enumerate(LIVE):
        offset = np.linalg.norm(data['goals'][ix,j]-frozen,axis=1)
        records[k]['offset_percentiles'] = np.percentile(offset,[50,90,100]).tolist()
    return records


def gate(panels,overall):
    def beats(row,keys):
        return all(row['online']['legal']['n']>row[k]['legal']['n'] for k in keys)
    return (all(beats(r,('frozen','reset')) for r in panels)
            and all(overall['online']['stable']['n']>=overall[k]['stable']['n'] for k in ('frozen','reset'))
            and len(overall['online']['legal']['launches'])>=2 and beats(overall,('wins','faults')))


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(o.__file__) for o in (trial,score,job,job.job,fit,skill,job.motor.path))
    setup = trial.prepare(files)
    _,_,prior,_,_,b,_,ref = setup
    groups,launch = b['group'][103:],b['launch'][103:]
    parts = []
    cpu = 0.
    for k in (0,1):
        f = ROOT/f'trial-{k}.npz'
        d = job.job.checked(f,files)
        cpu += _read(f.with_suffix('.json'))['cpu']
        stream = trial.Stream(prior)
        np.testing.assert_array_equal(d['index'],103+np.flatnonzero(groups==k))
        for j,i in enumerate(d['index']):
            r = trial.actions(stream,setup,i)
            for key,v in r.items():
                np.testing.assert_array_equal(d[key][j],v)
            writes = stream.update(d['q'][j],d['outcome'][j,N:,0],32+b['lead'][i])
            np.testing.assert_array_equal(d['writes'][j],writes)
        parts.append(d)
    data = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    np.testing.assert_array_equal(data['index'],np.arange(103,155))
    y = data['outcome']
    np.testing.assert_array_equal(y[:,:4],ref['outcome'][:,5:9])
    u = data['u'][:,:N].reshape(len(y),-1,4,46,5)
    fixed = dict(hit=data['hit'][:,:N].reshape(len(y),-1,4),outcome=y[:,:N].reshape(len(y),-1,4,3),
                 effort=np.linalg.norm(u-u[:,:1],axis=(3,4)))
    masks = [groups==0,groups==1,groups>=0]
    a,b,pooled = [score.performance(dict(launch=launch),fixed,ix) for ix in masks]
    verdict = score.verdict([a,b],pooled)
    h,i,all_cases = [online(data,launch,ix) for ix in masks]
    verdict['online'] = gate([h,i],all_cases)
    stable = fixed['outcome'].all(3).any(2)
    unique = np.flatnonzero(stable[:,1]&~stable[:,[0,2,3,4]].any(1))
    return dict(panels=[a,b],overall=pooled,streams=[h,i],live=all_cases,unique=unique.tolist(),
          launch=launch.tolist(),verdict=verdict,branches=int(y[...,0].size+2*y[...,0].sum()),
          cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['verdict'],r['unique'],r['cpu'],r['branches'])
    for s in [*r['panels'],r['overall']]:
        for k,p in s.items():
            print(k,p['hit'],p['legal'],p['stable'],
                  *[(p[v]['n'],len(p[v]['saved']),len(p[v]['lost']),len(p[v]['launches']))
                  for v in ('first_legal','first_stable','any_legal','any_stable')])
    for s in [*r['streams'],r['live']]:
        for k,p in s.items():
            print(k,p['first_five'],p['writes'],p['moved'],p['legal']['n'],p['stable']['n'],
                  p['legal']['saved'],p['legal']['lost'])
