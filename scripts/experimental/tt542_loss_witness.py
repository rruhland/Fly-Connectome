"""Physical and public trace of an exact protected opening later lost by the shutter."""
from argparse import ArgumentParser
from contextlib import closing
from math import ceil
from unittest.mock import patch
import numpy as np
from . import tt542_shutter_retention as T
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance,guarded,verify_clearance

OUT=T.ROOT/'paid-loss-native-trace.json'

def replay(point,role,reader):
    S=T.S;a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    a.launch(point['shot'],card=point['card']);a.partner.reset(seed=point['card']['seed']);guarded(a,reader)
    vision=S.Shutter(rig,a.control_dt) if role=='shutter' else S.V.Interleaved(rig,a.control_dt,False)
    driver=S.C.servo.phase.Player('phased')
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    f=point['placements']['delivered'][0];hits=f['near_contact']
    end=ceil((hits['time']+.08 if hits else point['terminal']['time'])*60.)
    public=[]
    for t,cmd in enumerate(point['actions']):
        q=a.joints.copy();stock,x,used,oldage,newage=vision.step(t,camera,q)
        check=driver.command(x,q,ref,stride,lo,hi)
        signed=np.asarray(cmd)
        if not np.array_equal(check,signed):raise ValueError(f'Original public control reconstruction differs {role}/{t}')
        if t<end:
            public.append(dict(clock=t,optical_stock=stock,optical_used=x,used_extra_odd=used,stock_sample_age=oldage,
                odd_sample_age=newage,encoder=q,ref=ref,current_action=signed,truth_evaluator_only=np.r_[a.ball.copy(),a.velocity.copy()]))
        o=a.exchange(signed,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*signed,lo,hi)
        if (o[2] or o[3]) and t+1!=len(point['actions']):raise ValueError('Fundamental native suffix changed')
    for k,y in ((a.events,'events'),(a.point_placements(),'placements')):
        if digest_json(k)!=digest_json(point[y]):raise ValueError('Signed actual contact/placement differs')
    verify_clearance(a)
    post=None
    if hits:
        post=next((e for e in a.events if e['kind']=='separation' and e.get('collider')=='learner_racket' and
                  e['time']>=hits['time']),None)
    return S.C.servo.util.normalize(dict(role=role,source_point=point['card']['id'],first_received=f,
        impact=hits,departure=post,terminal=point['terminal'],clearance=a.clearance_result(),controls=len(point['actions']),
        first_original_awarded=bool(point['counted_times']),public_trace=public))

def witness(core):
    T.seal();r=_read(T.REPORT)
    selected=next((q for q in r['rows'] if q['exact_original_opening'] and
              q['exact_original_opening']['same_flight_and_signed_prestrike'] and q['exact_original_opening']['pay']==[True,False]),None)
    if selected is None:return None
    i=selected['index'];j=selected['exact_original_opening']['point_index'];T.S.C.worker([core]);R=[]
    with (closing(T.S.M.C.core.arena(detail='cad')) as cad,
          patch.object(T.S.M.C.core,'draw',T.S.C.plan.DRAW),T.S.C.NEAR.local.partner.enabled([])):
        K=CourtClearance(cad.model,articulated=True)
        for f,role in ((T.stock(i),'stock'),(T.output(i),'shutter')):
            z=replay(_read(f)['points'][j],role,K);z.update(source=str(f),sha256=_hash(f));R.append(z)
    a,b=R
    first=selected['pairing'][j]['oldfirst_changed_command']
    q=a['public_trace'][first];w=b['public_trace'][first]
    if (q['truth_evaluator_only'],q['encoder'],q['ref'])!=(w['truth_evaluator_only'],w['encoder'],w['ref']):
        raise ValueError('First changed control did not start at identical attained physical snapshot')
    def err(obs,v):
        if obs is None:return None
        t=np.asarray(v['truth_evaluator_only']);x=np.asarray(obs)
        return [float(np.linalg.norm(x[:3]-t[:3])*1000.),float(np.linalg.norm(x[3:]-t[3:]))]
    D=[]
    for z in b['public_trace']:
        if z['used_extra_odd'] and first<=z['clock']<first+7:
            D.append(dict(clock=z['clock'],old_error_mm_mps=err(z['optical_stock'],z),odd_error_mm_mps=err(z['optical_used'],z)))
    _write(OUT,dict(protocol_sha256=_hash(T.PLAN),comparison_sha256=_hash(T.REPORT),id=selected['id'],first_action_change=first,
           first_change_same_physical_state=True,original_and_shutter_error_at_first_change=[err(q['optical_used'],q),err(w['optical_used'],w)],
           early_odd_errors=D,proof=R,scope='Diagnostic only. Signed historical commands drove native replay, public computation was checked in shadow, native truth exported strictly for evaluator.'))
    print('TT542 exact paid loss',selected['id'],first,D,flush=True)
    return R

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=4)
    a=p.parse_args();witness(a.core)
