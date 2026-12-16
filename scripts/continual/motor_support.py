"""CL334. Which command directions are exercised across tasks? Diagnostic only."""
from pathlib import Path
from time import process_time
import numpy as np
from . import wrist_coordination as drop
from .wrist_coordination import training,_read,digest
from .apex_memory_trials import _write

ROOT = Path('artifacts/cl334_motor_support')


def spectrum(x):
    _,s,basis = np.linalg.svd(x,full_matrices=False)
    p = s*s/(s@s)
    return basis,dict(energy=p.tolist(),rank=float(np.exp(-p@np.log(p))))


def fraction(x,basis):
    energy = np.linalg.norm(x@basis[-2:].T)**2
    return float(energy/np.linalg.norm(x)**2)


def error(x,true,estimate):
    send = np.clip(x@np.linalg.inv(estimate).T,-.8,.8)
    delivered = np.clip(send@true.T,-.8,.8)
    return float(np.linalg.norm(delivered-x)/np.linalg.norm(x))


def pulses(games,key):
    initial,later = [],[]
    for g in games:
        inputs = np.vstack([p[key] for p in g['points']])[:,:5]
        times = [r['tick'] for r in g['requests']]
        for start,end in zip(times,times[1:]+[len(inputs)],strict=True):
            initial.extend(inputs[start:start+12])
            later.extend(inputs[start+12:end])
            assert end-start>=12
    return np.array(initial),np.array(later)


def amplitude(x):
    active = np.linalg.norm(x,axis=1)
    return np.percentile(active[active>1.e-8],[10,50,90]).tolist()


def analyze(games,rows,bank):
    true = bank['supplied']
    first,late = pulses(games,'actions')
    early_u,late_u = pulses(games,'issued')
    assert len(first)==games[-1]['history']*12
    basis,stats = spectrum(first)
    input_basis,input_stats = spectrum(early_u)
    wrist = []
    for r in rows:
        u = np.array(r['trial']['actions'])[:,:5]
        t = next(e['step'] for e in r['trial']['events'] if e['kind']=='contact')
        assert np.max(abs(u))<=.8 and np.max(np.abs([h[2] for h in r['history']]))<.8
        np.testing.assert_allclose(np.array([h[2] for h in r['history']])@true.T,u,atol=1.e-12)
        wrist.append(u)
        assert t>0
    total = np.vstack(wrist)
    prefix = np.vstack([x[:next(e['step'] for e in r['trial']['events'] if e['kind']=='contact')]
                        for x,r in zip(wrist,rows,strict=True)])
    values = {}
    for name,x in [('early',first),('later',late),('whole',np.vstack([first,late])),
                   ('wrist',total),('descent',prefix)]:
        values[name] = dict(amplitude=amplitude(x),weak=fraction(x,basis),
                            errors={k:error(x,true,m) for k,m in bank.items()})
    weak = (total@basis[-2:].T)@basis[-2:]
    errors = [error(x,true,bank['carry']) for x in (weak,total-weak)]
    inputs = dict(early=fraction(early_u,input_basis),later=fraction(late_u,input_basis),
                  wrist=fraction(total@np.linalg.inv(true).T,input_basis))
    supported = values['wrist']['weak']>=2*values['early']['weak'] and errors[0]>errors[1]
    return dict(table=stats,issued=input_stats,input_weak=inputs,values=values,
                weak_strong_error=errors,supported=supported)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(drop.__file__)}
    panels = []
    for p in range(2):
        src = training.ROOT/f'live-{p}.json.gz'
        paths = [drop.ROOT/f'case-{2*p+i}.json.gz' for i in (0,1)]
        files.update([src,*paths])
        d = _read(src)
        z = [_read(path) for path in paths]
        for record in [d,*z]:
            assert all(digest(f)==v for f,v in record['pins'].items())
        assert z[0]['maps']==z[1]['maps']
        bank = {k:np.array(v) for k,v in z[0]['maps'].items()}
        rows = [next(r for r in g['rows'] if r['role']=='supplied') for g in z]
        panels.append(analyze(d['games'],rows,bank))
    return dict(cpu=process_time()-start,panels=panels,supported=all(v['supported'] for v in panels),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['supported'])
    for p in result['panels']:
        print(p['table'],p['input_weak'],p['weak_strong_error'])
        for k,v in p['values'].items():
            print(k,np.round([*v['amplitude'],v['weak'],*v['errors'].values()],3))
