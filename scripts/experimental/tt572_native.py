"""Physical centered-feedback comparison on existing matched and old full controls."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt572_success_centered as C,tt568_full_streaks as full
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=C.ROOT;PLAN=ROOT/'native-protocol.json'
T=C.T;S=T.S


def seal():
    if PLAN.exists():return check()
    p=C.check();authority=_read(ROOT/'authority.json');previous=full.check()
    if not authority['native_gate'] or authority['model_sha256']!=_hash(C.MODEL):raise ValueError('No fixed centered authority')
    old=[]
    for i in (0,1):
        d,k,ident=full.context(previous,'retention',i);path=full.path('retention',i,'tt553');z=_read(path)
        if not z['complete']:raise ValueError('Historical ordinary baseline not completed')
        S.match.verify_stream(z,d,k)
        if {v['card']['id'] for v in z['points']} & set(p['model_training_release_ids']):
            raise ValueError('Old continuation overlaps learned feedback source')
        old.append(dict(index=i,id=ident,baseline=str(path),score=z['returns']))
    if [(q['id'],q['score'])for q in old]!=[(3719,53),(11712,19)]:raise ValueError('Unexpected old controls')
    files=[Path(__file__),C.PLAN,C.MODEL,ROOT/'authority.json',Path(C.__file__),Path(T.__file__),
        full.PLAN,Path(full.__file__),*[Path(q['baseline'])for q in old]]
    out=dict(schema='tt572_centered_frozen_same_receive_old_skill_native_v1',core=1,niceness=5,
        old=old,held=p['held'],pins={str(f):_hash(f) for f in files},
        amendment='Before anyTT572native, strengthen originalproposed7/4controls4084/10932to preassignedTT568strongestoldperwidth '
            '3719/11712(53/19). No newpolicyoutcome inspected andno matrix/center/metric/gain change. '
            'Preserve original cheapplan andmakeamendmentexplicit.',
        held_protocol='ExactTT568sameincomingcut andactualfulloriginal30Hzpubliccamera. One originalcurrentTT553sentinel must '
            'repeat entireprioractions/events/placements/cut/payoff. Then allfourheldroots run frozen centeredcurrentfeedback. '
            'Aftercurrentofficialaward the originalTT568probe restoresTT553foractualfollowingreply. '
            'This is a same-receive intervention, not autonomous earlier-rollin. ExistingverifiedTT568stock controls retainedasbaseline.',
        old_protocol='Current authenticatedTT568actualTT553whole-streak baselines53/19are reused, not silently rerendered. '
            'Candidate uses same originalTT568publicphase0arming/outwarddisarm, original30HzTT546ROI, normalTT478physical '
            'responses and exactsourcepreassignedwin-carryschedule, naturalarmfaultororiginalnativecap. '
            'All launchcards/continuations remain sourceheld frommatrix/centers. No primitive/scorer/IDis an actioninput.',
        endpoints='Allfourheldcurrentpaid/powered/following, distinguish novelpaid from trainingexactzeros. '
            'Actual fulloldcounts, first-payretention, zeros/censors andphysicalrealizedincomingdifferences. '
            'No fitting orparameteralternative after failures. No freshdrawqualification orlargerlessonacquisition.')
    _write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT572 native fixed source differs:{f}')
    return p


def load():
    with np.load(C.MODEL) as z:return C.Field(z['W'],z['centers'])


def report():
    p=check();rows=[]
    for c in p['held']:
        f=ROOT/f"held-{c['trial_index']:02}-centered.json.gz"
        if f.exists():
            q=_read(f);a=_read(Path(c['stock_source']))
            rows.append(dict(id=c['id'],originally_paid=c['paid'],baseline=a['target'],centered=q['target'],
                exact_cut=q['cut']==a['cut'],changed=sum(np.max(abs(np.asarray(z['delta'])))>.025 for z in q['examples']),
                censored=q['censored']))
    old=[]
    for c in p['old']:
        f=ROOT/f"old-{c['index']:02}-centered.json.gz"
        if f.exists():
            q=_read(f);old.append(dict(id=c['id'],baseline=c['score'],centered=q['returns'] if q['complete'] else None,
                complete=q['complete'],censored=q.get('native_censored',False),points=len(q['points'])))
    out=dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(C.MODEL),complete=len(rows)==4 and len(old)==2,
        held=rows,old=old,training_exactzero_is_not_novelpaidguarantee=True)
    _write(ROOT/'native-results.json',S.C.servo.util.normalize(out));return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();S.C.worker([p['core']]);field=load();source=T.check()
    first=source['held'][0];sentinel=ROOT/'baseline-sentinel.json.gz'
    if not sentinel.exists():
        q=T.acquire(source,first,'stock');old=_read(T.dest(first,'stock'))
        same={k:digest_json(q[k])==digest_json(old[k]) for k in ('actions','events','placements','cut','target')}
        if not all(same.values()):raise ValueError('Current originalTT568closedloop baseline no longer exact')
        _write(sentinel,dict(record=q,match=same,protocol_sha256=_hash(PLAN)))
    print('TT572 originalclosedloop baseline exact',flush=True)
    for c in source['held']:
        f=ROOT/f"held-{c['trial_index']:02}-centered.json.gz"
        if not f.exists():
            with patch.object(T,'direct',field.direct):q=T.acquire(source,c,'centered',field.W)
            old=_read(T.dest(c,'stock'))
            if q['cut']!=old['cut']:raise ValueError('Centered matched body/public/signed prefix differs')
            _write(f,dict(q,tt572_protocol_sha256=_hash(PLAN)))
        q=_read(f);print('TT572 actualheld',c['id'],q['target'],flush=True);report()
    previous=full.check()
    for c in p['old']:
        path=ROOT/f"old-{c['index']:02}-centered.json.gz";d,k,_=full.context(previous,'retention',c['index'])
        z=_read(path) if path.exists() else dict(protocol_sha256=_hash(PLAN),points=[],returns=0,complete=False)
        if not z.get('native_censored'):S.match.verify_stream(z,d,k)
        while not z['complete'] and not z.get('native_censored'):
            j=len(z['points']);card,shot=S.match.serve(d,k,j)
            with patch.object(T,'direct',field.direct):one=full.episode(card,shot,j,z['returns'],field.W)
            z['points'].append(one)
            if one['reason']=='timeout':z['native_censored']=True
            else:
                z.update(returns=one['closing_count'],complete=one['reason']=='arm_fault');S.match.verify_stream(z,d,k)
            _write(path,z)
        print('TT572 actualold',c['id'],z['returns'],z['complete'],flush=True);report()
    _write(ROOT/'native-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'));q=a.parse_args()
    result=globals()[q.stage]()
    if q.stage=='seal':print(_hash(PLAN),result['old'],flush=True)
