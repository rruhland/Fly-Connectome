"""CL869. Rebuild memory, outcome equations, sensor delivery, writes and native desk outcomes."""
import json
from math import isclose
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rebound_power as job, flight_error_score as ref

ROOT, room, run, sim, donor = job.ROOT, job.room, job.run, job.sim, job.donor
audit, base, timing = ref.audit, ref.base, ref.timing
FILTERS = Path('artifacts/cl758_table_tool/prior.json')
TAPS = [np.diff(np.r_[0,x,0])+np.eye(1,len(x)+1)[0] for x in json.loads(FILTERS.read_text())]
LEVER = [-4.935509953355506,-5.402940663393266,-4.153562072358399]


def validate(note):
    h = note['h']
    limit = 8*donor.STEP
    x = np.asarray(note['dual'])
    columns = []
    # Integrate displacement and interpolate rates independently for every lag.
    lag = h-np.arange(int(np.ceil(h)))
    for gain,w in zip(LEVER,note['weights'],strict=True):
        p = np.clip(lag[:,None]-np.arange(len(w)),0.,1.)@w
        rates = []
        for tap in TAPS:
            response = np.convolve(w,tap)
            rate = np.interp(lag-.5,np.arange(-1,len(response)+1),np.r_[0,response,0])
            rates.append(rate*gain*.030)
        columns.append(np.column_stack([p,*rates]))
    a = np.stack(columns)
    changes = limit*np.tanh(a@x/limit)
    residual = np.r_[note['aim'],np.repeat(note['demand'],len(TAPS))]-note['pending']
    norm = np.r_[.35**2,np.repeat(.016**2*len(TAPS),len(TAPS))]
    np.testing.assert_allclose(changes[:,0],note['change'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.einsum('itm,it->m',a,changes)+norm*x,residual,rtol=0,atol=2e-9)


def memory(row,last):
    assert row['before'] == last
    role = row['role']
    expected = last
    seen = False
    for t in row['trace']:
        e = t['effect']
        o = t['rebound']['initialOpen']
        ratio = t['rebound']['used']
        if o and last is not None and role in ('carry','both','wrong'):
            use = np.clip(1.6-last,.4,1.05) if role=='wrong' else last
            assert ratio == use
            opened = t['opening']
            rise = o['rise']*use/.8
            time = o['time']+2*(rise-o['rise'])/job.prev.G
            if 0 < time-o['at'] < 14/30 and rise>.25:
                assert isclose(time,opened['time']) and isclose(rise,opened['rise'])
                assert isclose(opened['effort'],np.clip((job.prev.JUMP/2-use*rise)/(1+use),-.45,.45))
            else:
                assert o==opened
        else:
            assert ratio is None and o==t['opening']
        if t['started'] and not t['stopped'] and e['ratio'] is not None and not seen:
            a = e['label']
            assert a and a['measured']-a['incoming']>.25
            expected = np.clip((a['outgoing']-a['measured'])/(a['measured']-a['incoming']),.4,1.05)
            seen = True
        if t['readout'] and role in ('both','power','wrong'):
            validate(t['readout'])
    assert row['after']==expected
    return row['after']


def verify(g):
    start = process_time()
    batch = list(room.jobs(g))
    seq = iter(sim.play.read(job.path(g)))
    states = dict.fromkeys(job.ROLES)
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with (room.view(g), patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(timing.face_response,'packets',lambda r: timing.packets(r,cost)),
          run.study.control.calibrated_engine(job.SCRIPT,(d for c,d in batch for _ in job.ROLES)) as engine,
          run.study.control.calibrated_engine(donor.SCRIPT,(d for c,d in batch)) as old,
          subprocess.Popen(['node',str(audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (case,delivery) in batch:
            rows = {}
            for k in job.ROLES:
                r = rows[k] = next(seq)
                timing.timing(r,cost)
                base.hands(r)
                ref.validate(dict(r,role='center'))
                prior = states[k]
                states[k] = memory(r,prior)
                other = rows['plain' if k in ('plain','power','carry') else 'power']
                change = audit.comparison.match(r,other)
                if k in ('both','carry','wrong') and change is not None:
                    assert prior is not None and r['trace'][change+15]['rebound']['used'] is not None
                if k=='plain':
                    original = job.prev.wrap(donor.bind(old,g,'broad'),'center')
                    audit.prior.verify(r,*run.arguments(case,k),original)
                play = job.prev.wrap(job.begin(engine,g,k,prior),'center')
                view,info = audit.prior.verify(r,*run.arguments(case,k),play)
                if case[1] is None:
                    assert prior == states[k]
                    m = dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    m = audit.full.measure(view,info,g)
                    m.update(movement={key:m[key] for key in ('actual','target')},
                             phase=room.PHASE[case[3]],change=change,hand=base.wrist(r),
                             prior=prior,saved=states[k])
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
    assert actuator.returncode == 0 and next(seq,None) is None
    return records, process_time()-start


def compare(groups,waits,holds,target):
    d = audit.comparison.grade(groups,waits,holds,target=target)
    tests = d.pop('tests')
    d.pop('specific')
    d.pop('improved')
    subsets = {}
    effects = {}
    for name,phases in [('first',['initial']),('repeat',['repeat']),('change',['change']),
                        ('restore',['restore']),('switch',['change','restore'])]:
        subset = {k:[r for r in rows if r['phase'] in phases] for k,rows in groups.items()}
        subsets[name] = {k:audit.full.summary(rows) for k,rows in subset.items()}
        effects[name] = {k:audit.full.compare(subset[target],rows,d['omitted'])
                         for k,rows in subset.items() if k!=target}
    return d,tests,subsets,effects


def nonnegative(e):
    return min(e['pair']['net'],e['triple']['net'])>=0


def grade(groups,waits,holds):
    d,tests,subsets,effects = compare(groups,waits,holds,'both')
    checks = {}
    for k in ('power','wrong','plain'):
        rep = effects['repeat'][k]
        checks[k] = dict(early=nonnegative(rep) and max(rep['pair']['net'],rep['triple']['net'])>0,
                         total=rep['active']['drop_best']>0,switch=nonnegative(effects['switch'][k]),
                         permission=tests[k]['permission'] and d['scores']['both']['misses']<=d['scores'][k]['misses'],
                         moving=tests[k]['moving'],settling=tests[k]['settling'])
    return dict(d,phases=subsets,paired=effects,checks=checks,passed=all(all(v.values()) for v in checks.values()))


def main():
    start = process_time()
    groups,waits,holds,cpu = base.collect(job.ROLES,verify,room.ROOMS)
    d = grade(groups,waits,holds)
    files = [Path(__file__),Path(job.__file__),Path(room.__file__),Path(job.prev.__file__),
             Path('scripts/continual/rebound_power.cjs'),Path('scripts/continual/body_diversity.cjs'),
             ROOT/'PROTOCOL.md',room.CAL,donor.STATE,donor.pair.host.CAL,FILTERS,
             *[job.path(g) for g in room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    report = dict(d,groups=groups,waits=waits,holds=holds,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    print(d['scores'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
