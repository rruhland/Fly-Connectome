"""CL1464. Offline paired solver branches. Optical inputs fixed, pitch feedback live."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource

import numpy as np

from . import cl1464_signed as motor
from .cl1464_signed import ROOT, OLD, MODES, UNIT

SOURCE = Path('artifacts/cl1439_spin_ambiguity')
PANEL = {'cl1434':'cl1434_lively_surface','cl1420':'cl1420_as_placed'}
DEG = 360/4096


def cpu():
    return sum(a.ru_utime+a.ru_stime for a in
               map(resource.getrusage,[resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path,expected):
    assert digest(path)==expected[str(path)]
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def history(base,files):
    from . import side_transfer, six_seconds, wrist_exchange
    src = OLD/'results.json'
    files.add(src)
    old = json.loads(src.read_text())
    rows = []
    for i in range(4):
        for role in ('half','static'):
            path = OLD/f'{role}-{i}.json.gz'
            files.add(path)
            d = load(path,old['pins'])
            make = side_transfer.transform(d['survey'],role,six_seconds.build,None,None)
            play = wrist_exchange.Earlier(make)
            p = make.__self__.player
            assert p.learn==(role=='half') and p.slope==base.effect[0,0]
            assert np.array_equal(p.model.gram,base.model.gram)
            initial = p.model.n
            first = second = None
            record = d['record']
            t0 = record['proof']['impacts'][0]['start']
            for j,(sample,expected) in enumerate(zip(record['history'],record['tape']['actions'],strict=True)):
                x,q = sample[:2]
                u = play.step(None if x is None else np.array(x),np.array(q))
                np.testing.assert_array_equal(u,expected[:5])
                if first is None and p.deadline is not None:
                    first = dict(tick=j,predicted=(p.deadline-j)/60,actual=t0-j/60,
                                 effort=float(p.effect[0,0]*(p.cue[0]@p.axis)),
                                 pitch=np.rint(u[1:4]*p.stride[1:4]/UNIT).astype(int).tolist())
                if second is None and first and p.deadline>60*t0+6:
                    next_time = record['proof']['impacts'][1]['start']
                    second = dict(tick=j,predicted=(p.deadline-j)/60,actual=next_time-j/60,
                                  effort=float(p.effect[0,0]*(p.cue[0]@p.axis)))
            assert first['tick']==old['rows'][i][role]['motion']
            rows.append(dict(index=i,role=role,ticks=j+1,first=first,second=second,updates=p.model.n-initial))
    return rows


class Sensor:
    """Independent implementation of the evaluator's pitch response and reversal wave."""
    def __init__(self,params,origin):
        self.gain = np.array(params[31:58]).reshape(3,9)
        self.wave = np.array(params[58:106]).reshape(12,4)
        self.sign = params[106]
        self.past = np.tile(np.array(origin,dtype=float),(10,1))
        self.travel = 0
        self.fired = -100.
        self.polarity = 0.
        self.j = 0

    def read(self):
        g = self.gain
        # Each step response starts at .04 of the first observed knot.
        weights = np.column_stack((.04*g[:,0],.96*g[:,:-1]+.04*g[:,1:],g[:,-1]))
        q = (np.diff(weights,axis=1,prepend=0)*self.past.T).sum(1)
        age = (self.j-self.fired)*1000/30
        if 0 < age < self.wave[-1,0]:
            q += self.polarity*np.array([np.interp(age,self.wave[:,0],x) for x in self.wave.T[1:]])/DEG
        return np.rint(q).astype(int)

    def write(self,command):
        delta = command[0]-self.past[0,0]
        if delta*self.travel<=0:
            if abs(self.travel)>=4 and (self.j+.21-self.fired)*1000/30 >= self.wave[-1,0]:
                self.fired = self.j+.21
                self.polarity = self.sign*np.sign(self.travel)
            self.travel = 0
        self.travel += delta
        self.past[1:] = self.past[:-1]
        self.past[0] = command
        self.j += 1


def issue(base,r,trace,mode):
    tape = np.array(r['commands'][0])
    j0,stop = r['lock'],r['length']
    origin = tape[j0-1]
    reader = Sensor(r['params'],origin[1:4])
    actor = motor.Signed(base,mode,origin[1:4]) if mode!='recorded' else None
    commands = tape.copy()
    for j,t in enumerate(trace[:stop]):
        q = reader.read()
        if actor is None or j<=j0:
            np.testing.assert_array_equal(q,np.rint(np.array(t['encoder'])/DEG),err_msg=str((r['seed'],j)))
        if j>=j0 and actor:
            ask = t['effect']['request']
            h = t['choice']['h'] if t['choice'] else None
            commands[j,1:4] = actor.read(t['obs']['now'],q,ask,h,tape[j,1:4])
        reader.write(commands[j,1:4])
    commands[stop:] = commands[stop-1]
    np.testing.assert_array_equal(commands[:j0],tape[:j0])
    np.testing.assert_array_equal(commands[:,::4],tape[:,::4])
    if actor is None:
        np.testing.assert_array_equal(commands,tape)
    assert np.max(abs(commands))<=34 and np.max(abs(commands-origin))<=34
    assert np.max(abs(np.diff(commands,axis=0)))<=8
    v = np.diff(commands[j0-1:stop,1:4],axis=0)
    acc = np.diff(v,axis=0,prepend=0)
    return commands,dict(first=v[0].tolist(),lead=actor.first if actor else trace[j0]['choice']['h']/30,
                         updates=actor.p.model.n-actor.initial if actor else None,
                         cost=float(np.mean(acc*acc)),travel=float(np.sum(abs(v))/3),
                         final=float(abs(commands[-1,1:4]-origin[1:4]).mean()))


def outcome(h):
    runs = np.cumprod((h[:,1:,0]>.05)&(h[:,1:,1]>=.045),axis=1).sum(1)
    return dict(first=h[:,0,:4].tolist(),second=h[:,1,:4].tolist(),runs=runs.tolist())


def grade(base,r,raw,test):
    trace = raw['trace'][r['cut']:]
    assert raw['seed']==r['seed'] and len(trace)==len(r['commands'][0])
    assert r['lock']==next(i for i,t in enumerate(trace) if t['started'])
    assert r['length']==next((j for j,t in enumerate(trace) if t['stopped']),len(trace))
    np.testing.assert_array_equal(np.rint(np.array([t['issued'] for t in trace])/DEG),r['commands'][0])
    u,m = zip(*(issue(base,r,trace,k) for k in MODES))
    first = trace[r['lock']]['effect']['request']
    assert abs(first['incoming']*base.effect[0,0]-first['effort'])<1e-8
    result = dict(seed=r['seed'],group=r['group'],offer=r['offer'],motor=m,effort=first['effort'])
    for key,mult in (('actual',1),('reverse',-1),('still',0)):
        p = np.array(r['params'])
        p[-4] *= mult
        h = test(p,u)
        if key=='actual':
            np.testing.assert_allclose(h[0,h[0,:,3]>0],r['checks'][0],atol=1e-7,rtol=0)
            start = trace[r['lock']]['obs']['now']
            result['lead'] = (h[:,0,3]-start).tolist()
            initial = h[:,0,[0,2,3]]
        else:
            np.testing.assert_array_equal(h[:,0,[0,2,3]],initial)
        result[key] = outcome(h)
    revision = next((t for t in trace[r['lock']:r['length']] if
                     t['effect']['n']==1 and t['effect']['request']),None)
    if revision:
        q = revision['effect']['request']
        now = revision['obs']['now']
        result['revision'] = dict(predicted=q['time']-.5-now,
                                  effort=float(q['incoming']*base.effect[0,0]),
                                  actual=[x[3]-now if x[3]>0 else None for x in result['actual']['second']])
    result['different'] = [next((i-r['lock'] for i,(a,b) in enumerate(zip(u[1],t)) if (a!=b).any()),None)
                           for t in u]
    return result


def summary(rows):
    def field(key):
        return np.array([[m[key] for m in r['motor']] for r in rows])
    def by_sign(sign):
        runs = np.array([r[sign]['runs'] for r in rows])
        power = runs>0
        second = np.array([r[sign]['second'] for r in rows])
        first = np.array([r[sign]['first'] for r in rows])
        touch = second[:,:,3]>0
        opens = np.array([r['offer']==0 for r in rows])
        def touched(x):
            return [float(np.median(v[k])) if k.any() else None for v,k in zip(x.T,touch.T)]
        out = dict(touches=touch.sum(0).tolist(),power=power.sum(0).tolist(),
                   lift=((second[:,:,0]>.05)&touch).sum(0).tolist(),
                   rises=((second[:,:,1]>=.045)&touch).sum(0).tolist(),
                   gains=(power&~power[:,:1]).sum(0).tolist(),
                   lost=(~power&power[:,:1]).sum(0).tolist(),
                   opening=power[opens].sum(0).tolist(),pairs=(runs>=2).sum(0).tolist(),
                   total=runs.sum(0).tolist(),first_lift=np.median(first[:,:,0],axis=0).tolist(),
                   first_rise=np.median(first[:,:,1],axis=0).tolist(),
                   first_speed_pass=(first[:,:,0]>.05).sum(0).tolist(),
                   first_rising=(first[:,:,0]>0).sum(0).tolist(),
                   second_speed=touched(second[:,:,0]),second_rise=touched(second[:,:,1]),
                   duration=touched(second[:,:,3]-first[:,:,3]))
        return power,out
    a,actual = by_sign('actual')
    b,reverse = by_sign('reverse')
    _,still = by_sign('still')
    diff = [r['different'][2] for r in rows]
    time = [r['lead'][1] for r in rows]
    revisions = [r['revision'] for r in rows if 'revision' in r]
    signed = [r for r in revisions if r['actual'][1] is not None]
    prior = np.array([r['predicted'] for r in signed])
    true = np.array([r['actual'][1] for r in signed])
    return dict(actual=actual,reverse=reverse,still=still,both=(a&b).sum(0).tolist(),
                changes_vs_frozen=sum(x is not None for x in diff),
                early_vs_frozen=sum(x is not None and x/30<t for x,t in zip(diff,time)),
                effort=float(np.median([r['effort'] for r in rows])),
                initial_request=np.median(field('first'),axis=0).tolist(),
                estimated=np.median(field('lead'),axis=0).tolist(),lead=float(np.median(time)),
                travel=field('travel').mean(0).tolist(),cost=field('cost').mean(0).tolist(),
                final=field('final').mean(0).tolist(),
                revision=dict(available=len(revisions),contact=len(true),
                              actual_s=float(np.median(true)),predicted_s=float(np.median(prior)),
                              lead=(true>0).sum().item(),abs_error_s=float(np.mean(abs(prior-true))),
                              effort=float(np.median([r['effort'] for r in signed]))))


def main():
    from . import sliding_impact as fork
    src = SOURCE/'results.json'
    pins = json.loads(src.read_text())['pins']
    files = {Path(__file__),Path(motor.__file__),src,ROOT/'PROTOCOL.md',
             Path('tests/test_cl1464_signed.py'),fork.CONTACT,fork.sim.CPP,Path(fork.__file__),
             Path('scripts/experimental/tt1065_rotary_transfer.py')}
    files.update(Path('scripts/continual')/name for name in
                 ('recorded_motion.cjs','repeat_settling.cjs','execution_memory.cjs','recall_plant.cjs',
                  'exposure_motor.cjs','next_flight.cjs','elbow_actuator.cjs'))
    files.update(map(Path,json.loads((OLD/'results.json').read_text())['pins']))
    extra = json.loads(gzip.decompress((OLD/'half-0.json.gz').read_bytes()))['pins']
    files.update(map(Path,extra))
    for name in ('artifacts/cl166_impact_readout/observations.npz',
                 'artifacts/cl448_table_snapshot/table.npz','scripts/continual/gravity_axis.py',
                 'scripts/continual/achieved_motion.py','scripts/continual/ball_effect.py'):
        assert digest(Path(name)) == extra[name]
    base = motor.table()
    old = history(base,files)
    print('Historical replay',sum(r['ticks'] for r in old),cpu(),flush=True)
    panels = {}
    with fork.runtime() as test:
        for k,folder in PANEL.items():
            path = SOURCE/f'{k}.json'
            saved = load(path,pins)['rows']
            files.add(path)
            audit = fork.verify(test,saved)
            rows = []
            holds = []
            for i in range(4):
                path = ROOT.parent/folder/'vision/local'/f'part-{i}.json.gz'
                files.add(path)
                traces = load(path,pins)
                assert [r['offer'] for r in traces]==list(range(9))
                assert not any(t['started'] for t in traces[-1]['trace'])
                holds.append(traces[-1]['seed'])
                for j,raw in enumerate(traces[:8]):
                    rows.append(grade(base,saved[8*i+j],raw,test))
            assert len(rows)==32
            stats = summary(rows)
            panels[k] = dict(audit=audit,rows=rows,stats=stats,holds=holds)
            print(k,stats['actual'],stats['revision'],cpu(),flush=True)
    def pass_panel(stats):
        a = stats['actual']
        return (a['first_lift'][1]>a['first_lift'][0] and a['power'][1]>a['power'][0]
                and a['opening'][1]>=a['opening'][0] and stats['both'][1]>=stats['both'][0])
    accepted = all(pass_panel(x['stats']) for x in panels.values())
    paths = {p.resolve().relative_to(Path.cwd()) for p in files}
    result = dict(roles=MODES,slope=float(base.effect[0,0]),old=old,panels=panels,
                  accepted=accepted,pins={str(p):digest(p) for p in sorted(paths)},cpu=cpu())
    print(accepted,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
