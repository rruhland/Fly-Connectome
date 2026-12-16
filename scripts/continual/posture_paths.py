"""CL364. Check optical fits against the full static CAD at the deployed stand."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
import numpy as np
from . import speed_envelope as fits,upper_access as cad,live_stand as stand,rally_losses as audit
from .speed_envelope import study,center,digest,_read,_write

ROOT = Path('artifacts/cl364_posture_paths')


def load(files,path):
    files.add(path)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    return data


def examples(player,sample,files):
    for slot in range(4):
        data = load(files,fits.ROOT/f'case-{slot}.json')
        for r,(_,h,meta) in zip(data['rows'],study.examples(slot,files),strict=True):
            assert all(r[k]==v for k,v in meta.items())
            yield h,r
    evidence = load(files,audit.ROOT/'results.json.gz')
    for i,role in enumerate(('center','frozen')):
        data = load(files,audit.job.game.ROOT/role/f'live-{i}.json.gz')
        expected = iter(evidence['rows']['reference_'+role])
        for g in data['games']:
            requests = iter(g['requests'])
            offset = 0
            for p in g['points']:
                for d in p['placements']['delivered']:
                    r = next(expected)
                    req = next(requests,None)
                    assert r['launch']==p['card']['id'] and r['leg']==d['leg']
                    if r['band'] not in ('low','both'):
                        continue
                    row = dict(launch=r['launch'],leg=r['leg'],player=role,group='low',
                               band=r['band'],legal=r['legal'],contact=r['contact'])
                    if req is None:
                        yield None,row
                        continue
                    cue = req['tick']-offset
                    _,x,q,ref = p['obs'][cue]
                    sep = audit.audit.audit.separation(p,'table',d['near_bounce'])
                    y = list(r['projection'])
                    y[2] += sep['time']-cue/60
                    h = dict(q=q,ref=ref,x=x)
                    row.update(y=y,cue=cue,available=60*y[2])
                    row['fits'] = fits.solve(player,sample,row,h)
                    yield h,row
                offset += len(p['obs'])
            assert next(requests,None) is None
        assert next(expected,None) is None


def motion(fit,limits,q,ref):
    target = np.array(fit['q'])
    speed = float(np.clip(fit['need']/max(1.e-10,fit['speed']),0.,1.))
    rate = np.array(fit['v'])*speed
    start = target-3*rate
    stride,lo,hi = limits[:,:5]
    # This screen is deliberately optimistic. It only times reference travel.
    fast = float(np.max(abs(start-ref)/(.8*stride))+5.)
    nominal = float(np.max(abs(start-q))/.045+5.)
    count = max(1,int(np.ceil(np.max(abs(start-q))/.035)))
    approach = np.linspace(q,start,count+1)
    drive = target+np.linspace(-3.,1.,17)[:,None]*rate
    assert np.max(abs(np.diff(approach,axis=0)))<=.03500001
    return approach,drive,dict(fast=fast,nominal=nominal,available=fit['clock'],
                spare=fit['clock']-fast,speed=fit['speed']*speed,
                within=bool(np.all(drive>=lo-1.e-9) and np.all(drive<=hi+1.e-9)))


def check(a,guard,player,h,fit):
    q,ref = np.asarray(h['q'][:5]),np.asarray(h['ref'][:5])
    approach,drive,timing = motion(fit,player.bank.limits,q,ref)
    def probe(joints):
        pose = player.arm.pose(joints)[0]
        gap,error,angle = cad.static(a,guard,joints,pose[:3]+player.shift,pose[3:])
        obstacles = guard.violations(a.data,update=False)
        return dict(clear=gap>=-.003,gap=float(gap),error=float(error),angle=float(angle),
                     blocked=[list(v[:2]) for v in obstacles])
    def worst(path):
        results = [probe(v) for v in path]
        k = int(np.argmin([r['gap'] for r in results]))
        return dict(**results[k],index=k,n=len(path))
    endpoint = probe(np.asarray(fit['q']))
    drive_check = worst(drive)
    approach_check = worst(approach)
    usable = fit['ok'] and endpoint['clear'] and drive_check['clear'] and timing['within']
    return dict(positive=fit['q'][1]>0,geometric=fit['ok'],endpoint=endpoint,drive=drive_check,
                approach=approach_check,timing=timing,usable=usable,
                path=usable and approach_check['clear'],timely=usable and approach_check['clear']
                and timing['spare']>=0)


def summary(rows,role):
    values = [r['checks'][role] for r in rows if r['checks']]
    def median(v):
        return float(np.median(v)) if v else None
    def totals(sub):
        return dict(n=len(sub),fit=sum(v['geometric'] for v in sub),
               endpoint=sum(v['endpoint']['clear'] for v in sub),drive=sum(v['drive']['clear'] for v in sub),
               usable=sum(v['usable'] for v in sub),path=sum(v['path'] for v in sub),
               timely=sum(v['timely'] for v in sub),time_only=sum(v['timing']['spare']>=0 for v in sub),
               nominal=sum(v['timing']['available']>=v['timing']['nominal'] for v in sub),
               medians={k:median([v['timing'][k] for v in sub]) for k in ('available','fast','nominal','spare')},
               center=median([v['endpoint']['error'] for v in sub]),
               angle=median([v['endpoint']['angle'] for v in sub]),
               collisions={k:dict(Counter(' / '.join(pair) for v in sub for pair in v[k]['blocked']))
                           for k in ('endpoint','drive','approach')})
    return dict(missing=len(rows)-len(values),all=totals(values),
                positive=totals([v for v in values if v['positive']]),
                negative=totals([v for v in values if not v['positive']]))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt37_opponent as live
    from scripts.experimental import tt29_arm_clearance as clearance,tt19_so101 as robot,tt20_fixture as fixture
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,study.game.motor.BANK,fits.static.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (fits,study,center,center.motor.job,stand,cad,audit,audit.audit,
        audit.audit.audit,audit.plane,body,live,clearance,robot,fixture,fits.static,fits.static.warning,
        fits.static.policy,fits.static.policy.flight,fits.static.motor.path))
    player = center.Player(body.Arm(),False)
    sample = fits.static.cloud(player.arm,player.shift,player.bank.limits)
    rows = []
    with stand.arena_context(),closing(live.arena()) as a:
        guard = clearance.ArmClearance(a.model)
        assert a.model.geom('cl026_support').id in guard.second and a.paddle_grip=='straight'
        for h,r in examples(player,sample,files):
            checks = {} if h is None else {k:check(a,guard,player,h,r['fits'][k]) for k in ('free','drive')}
            rows.append(dict(**r,checks=checks))
            if len(rows)%10==0:
                print(len(rows),flush=True)
    groups = {k:[r for r in rows if r['group']==k] for k in ('opening','earned','low')}
    groups['stable'] = [r for r in groups['earned'] if r['stable']]
    assert [len(g) for g in groups.values()]==[12,28,19,20]
    scores = {k:{name:summary(g,name) for name in ('free','drive')} for k,g in groups.items()}
    return dict(cpu=process_time()-start,rows=rows,scores=scores,
         passed=scores['low']['free']['positive']['usable']>=4,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for group,g in d['scores'].items():
        for role,r in g.items():
            for sign in ('positive','negative'):
                v = r[sign]
                print(group,role,sign,*[v[k] for k in ('n','fit','endpoint','drive','usable','path','timely')])
    print(d['cpu'],d['passed'])
