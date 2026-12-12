"""Local physical controllability on mixed right exposures via balanced motor probes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt936_lateral_options as K
from .tt4_transfer_trial import _read,_write,_hash

S,O,G = K.S,K.O,K.G
ROOT = Path('artifacts/tt940_right_probes')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(K.PLAN)
    pins = p['pins']
    files = [Path(__file__),K.PLAN,K.ROOT/'summary.json']
    jobs = []
    for job,h in zip(p['jobs'],_read(K.ROOT/'summary.json')['files'],strict=True):
        f = K.path(job['i'],job['j'])
        assert _hash(f)==h
        if any(c['key']=='right' for c in job['cases']):
            jobs.append(dict(job,facts=str(f)))
            files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,delta=.14,begin=7,duration=4,
        method='All eleven TT936 right movements from the recorded '
        'mixed player, seven wins and four faults. Reissue each active '
        'tape and independently probe both signs on each of five active '
        'joints for four controls at +7. Fixed remainder, no feedback '
        'readjustment. Native reward on original arrival. Log paid shots '
        'and losses by joint, test if small physical corrections are '
        'available across failures. Diagnostic oracle only.',
        gate='If at least three of four failed right shots have a legal '
        'neighbor, test learning the direction of outgoing effects using '
        'earlier approaches. If fewer, examine preparation and achievable '
        'contact orientation. No use of factual future movements in play.'))


def probe(a,pt,rows,p):
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    t = 0
    records = []
    for r in rows:
        c = r['case']
        if c['key']!='right':
            continue
        while t<c['t']:
            end,cap,_ = O.advance(a,np.array(pt['actions'][t]))
            assert not end and not cap
            t += 1
        st = O.save(a)
        base = r['records'][int(c['use'])]
        y = []
        for j in range(-5,6):
            tape = np.array(base['tape'])
            if j:
                u = tape[p['begin']:p['begin']+p['duration'],abs(j)-1]
                u[:] = np.clip(u+np.sign(j)*p['delta'],-.8,.8)
            v = O.branch(c,st,tape)
            if not j:
                assert v==base['replay']
            events = [e for e in a.events if e['step']>=t and e['kind'] in ('separation','point','legal_return')]
            y.append(dict(j=j,v=v,events=events))
        O.load(a,st)
        records.append(dict(case=c,results=y))
    return records


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([4])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    files,results,cpu = [],[],0.
    for job in p['jobs']:
        f = ROOT/('probes-%02d-%02d.json.gz'%(job['i'],job['j']))
        if not f.exists():
            t = process_time()
            pt = _read(Path(job['f']))['points'][job['j']]
            rows = _read(Path(job['facts']))['rows']
            with G.context(a),S.C.NEAR.local.partner.enabled([]):
                records = probe(a,pt,rows,p)
            _write(f,dict(job=job,records=records,protocol=_hash(PLAN),cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['job']==job
        files.append(_hash(f))
        cpu += z['cpu']
        for r in z['records']:
            c = r['case']
            paid = [v['j'] for v in r['results'] if v['v']['legal']]
            assert (0 in paid)==c['paid']
            results.append(dict(i=job['i'],leg=c['leg'],base=c['paid'],paid=paid))
            print(results[-1],flush=True)
    assert len(results)==11 and sum(r['base'] for r in results)==7
    saves = sum(not r['base'] and bool(r['paid']) for r in results)
    print(saves,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,results=results,
                                   cpu=cpu,saves=saves,advance=saves>=3))


if __name__=='__main__':
    globals()[sys.argv[1]]()
