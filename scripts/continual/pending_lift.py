"""CL1040. Intervene on actions after a public speed prediction."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

import numpy as np

from . import mode_play as run,recalled_lesson as old,rate_debt as rates
from .mode_play import sim,play,base,fit
from .camera_carry_score import load,score

ROOT = Path('artifacts/cl1040_pending_lift')
SCRIPT = Path(__file__).with_suffix('.cjs')


def predict(trace,params):
    a = trace[-1]['readout']
    h = a['h']
    z = np.array([t['encoder'] for t in trace])@rates.LEVER
    # Difference only issued commands strictly before the decision.
    u = np.diff([t['issued'][1:4] for t in trace[:-1]],axis=0)[-8:][::-1]
    w = np.array(a['weights']).T
    future = [sum((d*w[j+k+1])@rates.LEVER for j,d in enumerate(u) if j+k+1<len(w)) for k in range(8)]
    vel = np.r_[np.diff(z),future]*30
    def estimate(tap):
        # The actor retains exactly one past change per filter coefficient.
        # Interpolate against a zero just outside its stored history.
        m = min(len(tap)-1,len(z)-1)
        ticks = np.arange(-m-1,8)
        values = np.r_[0.,vel[-8-m:]]
        return float(tap@np.interp(h-.5-np.arange(len(tap)),ticks,values,left=0.,right=0.))
    baseline = list(map(estimate,rates.TAPS))
    np.testing.assert_allclose(baseline,np.array(a['pending'][1:])*1000,atol=1e-6,rtol=0)
    result = dict(bank=mean(baseline),rigid=estimate(np.ones(1)))
    for name,p in params.items():
        tap = np.diff(np.r_[0.,run.kernel(p),0.])
        tap[0] += 1
        result[name] = estimate(tap)
    return result


def choices(trace):
    out = {}
    for j,v in enumerate(trace):
        e,a = v['effect'],v['readout']
        if not a or v['stopped']:
            continue
        if e['n']==1 and e['cue']:
            out.setdefault('cue',j)
        if e['n']==2 and not e['cue']:
            out.setdefault('confirmed',j)
    return {j:k for k,j in out.items()}


def velocity(w,t):
    j = np.searchsorted(w.times,t-1.e-10)
    assert 0<j<len(w.times)
    a,b = w.times[j-1:j+1]
    return float((w.rig.face(w.sample(b))-w.rig.face(w.sample(a)))[2]*1000/(b-a))


def session(g):
    start = process_time()
    rows = [r for r in sim.play.read(base.path(g)) if r['role']=='startup']
    first = rows[0]
    params = dict(local=fit.identify(fit.camera.observe(first['trace'],0,2.,0.),first['delay_ms']),
                  swapped=run.swapped(g))
    commands,cuts,marks = [],[],[]
    for r in rows:
        commands.extend(old.chain(r))
        trace = r['trace']
        at = choices(trace) if r['offer'] and r['level'] else {}
        marks.append(at)
        for j in sorted(at):
            predict(trace[:j+1],params)
            cuts.append(len(commands)-len(trace)+j)
    packet = dict(commands=[t['issued'] for t in commands],indices=cuts,sign=first['sign'],
                  alternate=play.job.run.alternate(g))
    data = json.loads(subprocess.check_output(['node',str(SCRIPT)],input=json.dumps(packet)+'\n',text=True))
    assert data['measured']==[t['measured'] for t in commands]
    tape,holds = iter(data['steps']),iter(data['holds'])
    last = None
    records = []
    for r,item,at in zip(rows,base.offers(g),marks,strict=True):
        (key,level,angle,j),place,wrist,offset = item
        with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
            rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
            def world():
                return sim.play.desk.World(rig,key['seed'],'drop')
            w = world()
            w.kind = 'empty'
            begin = -55-len(r['warm'])
            if last is None:
                w.times[0] = begin/30
            else:
                play.transfer(last,w,begin/30)
            for i in range(begin,-15):
                w.advance(i,next(tape))
            last = world()
            play.transfer(w,last,-.5)
            last.frames[-1] = replace(last.frames[-1],ball=last.start,fingers=last.start)
            out = dict(g=g,seed=r['seed'],level=level,flex=key['flex'],forecasts={})
            if level and r['offer']:
                records.append(out)
            trace = r['trace']
            for idx,v in enumerate(trace):
                i = v['i']
                if idx in at:
                    branch = world()
                    play.transfer(last,branch,i/30)
                    branch.kind = 'empty'
                    for k,steps in enumerate(next(holds)):
                        branch.advance(i+k,steps)
                    h = v['readout']['h']
                    when = (i+h)/30
                    datum = dict(i=i,h=h,values=predict(trace[:idx+1],params),held=velocity(branch,when))
                    out['forecasts'][at[idx]] = datum
                    if len(r['contacts'])>=3:
                        t = r['contacts'][2]['time']
                        if i/30<t-1e-10 and t<=branch.times[-1]:
                            datum.update(lead=1000*(t-i/30),error=1000*(when-t),at_hit=velocity(branch,t))
                last.advance(i,next(tape))
            assert last.hits==r['contacts'] and last.end==r['end']
            for d in out['forecasts'].values():
                if 'lead' in d:
                    d.update(actual=velocity(last,last.hits[2]['time']))
    assert next(tape,None) is next(holds,None) is None
    return records,process_time()-start


def summary(rows,stage):
    values = [r['forecasts'][stage] for r in rows if stage in r['forecasts']]
    hits = [v for v in values if 'lead' in v]
    result = dict(n=len(rows),seen=len(values),hits=len(hits))
    if values:
        for name in values[0]['values']:
            diff = [v['values'][name]-v['held'] for v in values]
            result[name] = [mean(map(abs,diff)),mean(diff)]
    if hits:
        result.update(lead=median(v['lead'] for v in hits),early=mean(v['error'] for v in hits),
                      timing=mean(abs(v['held']-v['at_hit']) for v in hits),
                      action=mean(abs(v['actual']-v['at_hit']) for v in hits))
    return result


def main():
    start = process_time()
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',*[Path(m.__file__) for m in (run,old,rates,rates.transfer)]}
    parent = load(run.ROOT/'results.json',files)
    files.update(map(Path,parent['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(session,range(4)))
    rows = sum(groups,[])
    parts = {'all':rows}
    for f in (False,True):
        for l in (.74,.83):
            parts[f'{f}_{l}'] = [r for r in rows if r['level']==l and r['flex']==f]
    result = dict(rows=rows,parts={k:{s:summary(v,s) for s in ('cue','confirmed')} for k,v in parts.items()},
                  cpu=sum(cpu)+process_time()-start,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in result['parts'].items():
        print(k,v)
    print(result['cpu'])


if __name__=='__main__':
    main()
