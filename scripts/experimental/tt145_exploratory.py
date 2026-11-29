"""Bounded physical falsification and early public-model error audit for TT145."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from . import tt145_two_clock as t
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded
from .tt41_shallow_grip import GripClearance
from .tt4_transfer_trial import _hash,_read,_write

ROOT=t.ROOT
PLAN=ROOT/'exploratory.protocol.json'
OUT=ROOT/'exploratory.json.gz'
SUMMARY=ROOT/'early-errors.json'
ID=6500


def contract():
    archive=_read(t.DRY)
    if not archive['complete']:raise ValueError('Use full frozen public model authority')
    branch=next(r for r in archive['rows'] if r['case']['id']==ID)
    d=branch['rollout'];root=d['roots']
    chosen=root.index('credited-1')
    if (not all(d['predictions']['nested'][chosen]['legal'])
            or d['predictions']['fixed'][chosen]['legal'][0]
            or d['predictions']['nested'][chosen]['radius']<.069):
        raise ValueError('This must be the declared model-only rim contrast')
    f=d['predictions']['hold']
    fixed=min(range(1,len(f)),key=lambda j:(-sum(f[j]['legal']),f[j]['score']))
    p=dict(authority=_hash(t.DRY),protocol=_hash(t.PLAN),exception_for=ID,
           branches=dict(stock=0,fixed=fixed,nested=chosen),names=dict(stock=root[0],fixed=root[fixed],nested=root[chosen]),
           rule='6500 is a single explicitly exploratory physical attempt, not held qualification. The nested '
                'option was already predicted 3/3 on public belief after a reached-state late search but its '
                'identical prelude with a shared late suffix fails nominally. The installed fixed arm is the '
                'best distinct endpoint-held prelude even without a modeled score. Both actually installed '
                'preludes still release to the regular physical optical/encoder stock late controller. Labels '
                'from these exact replays do not select a candidate. All four original acquisition cases also '
                'replay ordinary aiming so actual errors of the old and one refreshed public forecast can be '
                'measured at identical prediction clocks, with no physical feedback sent to either forecast.')
    if not PLAN.exists():_write(PLAN,p)
    if _read(PLAN)!=p:raise ValueError('Changed exploratory physics or rule')
    return p,archive


def annotate(row,cached):
    m=row['measurement'];h=cached['rollout']['horizon']
    available=m['frames']
    trace=np.asarray(cached['rollout']['nominal_ray'])
    root=available[0]['tick'] if available else None
    if root is None:return dict(unavailable='no public early interval')
    touch=next((e for e in row['events'] if e['kind']=='contact' and e.get('side')==1 and e['time']>=root*t.DT),None)
    result=[]
    for a in available:
        i=a['tick']-root
        if touch and touch['time']<=a['tick']*t.DT:break
        pb=np.asarray(a['truth'])
        old=trace[i,:6]
        result.append(dict(tick=a['tick'],model_minus_plant=(old-pb).tolist()))
    refresher=m['refreshed']
    metrics=None
    if result and result[-1]['tick']==root+h and refresher and refresher.get('boundary') is not None:
        actual=np.asarray(available[-1]['truth'])
        a=np.array(result[-1]['model_minus_plant'])
        b=np.asarray(refresher['boundary'])-actual
        metrics=dict(open=dict(pos=float(np.linalg.norm(a[:3])),vel=float(np.linalg.norm(a[3:])),signed=a.tolist()),
                     reobserve=dict(pos=float(np.linalg.norm(b[:3])),vel=float(np.linalg.norm(b[3:])),signed=b.tolist()),
                     observation_ticks_after=refresher['tick']-root)
    return dict(window=result,at_boundary=metrics)


def cad(a,guard,c,source,row):
    a.launch(source['shot'],card=c);a.partner.reset(seed=c['seed'])
    guarded(a,guard)
    for u in row['actions']:a.exchange(u,t.mpc.FAR_COMMAND)
    if digest_json(a.events)!=digest_json(row['events']):
        raise ValueError('Independent CAD replay changed actually issued motion')
    check=a.clearance_result()
    if check['samples']!=round(a.data.time/a.model.opt.timestep):
        raise ValueError('CAD audit missed a native solver state')
    a.sample_clearance(False)
    return check


def run():
    p,_=t.roster();plan,saved=contract()
    src={path:_read(Path(path)) for path in {r['case']['source'] for r in saved['rows']}}
    ready=np.asarray(src[str(t.SOURCE)]['ready'])
    reserved={r['id'] for r in p['cases']}
    atlas=t.PoseAtlas(reserved)
    with np.load(t.mpc.BANK) as d:raw=t.mpc.DeepField(d,'local')
    rank=t.season.fresh.shot.Coverage(_read(t.season.fresh.RISK))
    d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if d['protocol']!=_hash(PLAN):raise ValueError('Changed exploratory source')
    with t.enabled(),t.mpc.centered(ready):
        a=t.mpc.arena();cad_arena=t.mpc.arena(width=64,height=48,detail='cad')
        guard=GripClearance(cad_arena.model,stock=True)
        res=t.mpc.resources(a)
        try:
            for s0 in saved['rows'][len(d['rows']):]:
                if not s0['public']:continue
                c0=deepcopy(s0)
                s=c0['case'];b=src[s['source']]
                c,r=b['cards'][s['i']],b['rows'][s['i']]
                roles=('stock','fixed','nested') if s['id']==ID else ('stock',)
                if s['id']==ID:c0['rollout']['choices']=plan['branches']
                arms={}
                for role in roles:
                    player=t.make(raw,rank,atlas,role,reserved)
                    try:
                        a0=t.follow(a,res,player,c,r,s,ready,cached=c0,measurement=True)
                        if a0 is None or not a0['same']:
                            raise ValueError('Model distinction did not keep the original physical far hit and bounce')
                        a0['clearance']=cad(cad_arena,guard,c,r,a0)
                        a0['model_error']=annotate(a0,c0)
                        arms[role]=a0
                    finally:player.close()
                d['rows'].append(dict(case=s,arms=arms))
                _write(OUT,d)
                print('TT145 actual',s['id'],[(k,v['legal'],v['answered'],
                    [len(e.get('issued',[])) for e in v['early']],
                    v['model_error']['at_boundary']) for k,v in arms.items()],flush=True)
        finally:res[0].close();a.close();cad_arena.close()
    s=dict(protocol=_hash(PLAN),rows=[
        dict(id=r['case']['id'],role=r['case']['role'],arms={
            k:dict(legal=v['legal'],answered=v['answered'],same=v['same'],
                   issued=sum(len(b.get('issued',[])) for b in v['early']),
                   between=v['model_error']['at_boundary'],clearance=v['clearance'])
            for k,v in r['arms'].items()}) for r in d['rows']])
    _write(SUMMARY,s)


if __name__=='__main__':
    run()
