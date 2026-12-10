"""Physically actuate the frozen TT538 half-frame readout at original camera cost."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt538_learned_half_frame as F
from .tt4_transfer_trial import _hash, _read, _write


V = F.V
RESULT = F.ROOT / 'native-report.json'
PROTOCOL = F.ROOT / 'native-protocol.json'
REGISTERED = F.ROOT / 'native-protocol-v1.json'
RUNNER = F.ROOT / 'registered-live-runner.py.txt'


def seal():
    p = F.seal(); optics = _read(F.GRADE)
    if not optics['advance'] or optics['model_sha256'] != _hash(F.MODEL) or optics['protocol_sha256'] != _hash(F.PLAN):
        raise ValueError('No pinned optical gain to justify native play')
    cards = p['decks']['play']
    paths = [F.PLAN,F.GRADE,F.MODEL,Path(__file__),V.RESULT,REGISTERED,RUNNER,
             *(V.filename('live','stock',c['ordinal']) for c in cards)]
    old=_read(REGISTERED)
    if old['cards']!=cards or old['pins'][str(Path(__file__))]!=_hash(RUNNER):
        raise ValueError('Previous live assignment or original source image changed')
    d = dict(cards=cards, pins={str(f):_hash(f) for f in paths},
        rules='All eight designated up front in TT538 protocol. Archived TT536 disabled stock physical points '
              'as the paired baseline; replay no redundant controls. No conditioning runtime intervention on '
              'native phase, stock outcomes, card or native flight. Render real stereo only on even control clocks. '
              'Learned output passed unchanged to the original frozen TT503 direct controller. Score native events.',
        validation_revision='Native placements contain tuples, whereas saved placements contain JSON lists. '
                            'Compare normalized wire values exactly. No change to actuation, model or assignment. '
                            'Preserve completed row 00 under the original registered runner.')
    if PROTOCOL.exists() and _read(PROTOCOL) != d:
        raise ValueError('TT538 live inputs or protocol changed')
    _write(PROTOCOL,d)
    return d


def play(card, model, stock):
    p=V.original(card);a,res=V.M.WORLD[0]; cam,rig,stride,lo,hi=res
    a.launch(p['shot'],card=p['card']);a.partner.reset(seed=p['card']['seed'])
    sense=V.Interleaved(rig,a.control_dt,dense=False);learned=F.Transition(model)
    ref=np.asarray(_read(V.C.NEAR.source.PLAN)['ready']).copy()
    driver=V.C.servo.phase.Player('phased')
    commands=[];visual=[];changes=[];cpu=0.;times=[];done=capped=False
    start=process_time();wall=perf_counter()
    with patch.object(V.M.C.core,'draw',V.C.plan.DRAW),V.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            q=a.joints.copy()
            base,_,_,age,_=sense.step(t,cam,q)
            tm=process_time()
            x=learned.step(t,base,age)
            secs=process_time()-tm
            cpu+=secs;times.append(secs)
            if not t%2 and x is not base:
                raise ValueError('Even observations must bypass the learned model')
            if x is not base:
                changes.append(dict(t=t,stock=base,learned=x,observed_joints=q,reference=ref))
            u=driver.command(x,q,ref,stride,lo,hi)
            commands.append(u.tolist()); visual.append(None if base is None else base.tolist())
            _,_,done,capped,_=a.exchange(u,V.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi)
            if done or capped:
                break
    n=len(commands)
    if sense.count['rendered_1'] or sense.count['rendered_0'] != (n+1)//2:
        raise ValueError('Changed original exposure cadence')
    events=list(a.events);placements=a.point_placements()
    if any(v['target']!=list(V.C.plan.DRAW(p['card'],v['leg'])) for v in placements['requested']):
        raise ValueError('Changed opponent')
    first=next((i for i,(u,v) in enumerate(zip(stock['actions'],commands)) if u!=v),None)
    if visual[:first] != stock['public_base'][:first]:
        raise ValueError('Before the first actual changed action the public stock optics must be identical')
    if first is None:
        normalize=V.C.servo.util.normalize
        for key,new in [('actions',commands),('events',events),('placements',placements)]:
            if V.digest_json(normalize(new)) != V.digest_json(stock[key]):
                raise ValueError(f'Identical controls failed exact old physical playback of {key}')
        if sense.K.hexdigest() != stock['archived_even_rgb_digest']:
            raise ValueError('Identical controls failed exact archived even RGB')
    if first is not None and not any(c['t']<=first for c in changes):
        raise ValueError('Public motor changed without any inferred frame')
    return V.C.servo.util.normalize(dict(id=card['id'],card=p['card'],shot=p['shot'],stage='play',role='learned',
        width=card['width'],old_flag=card['old_opening_paid'],actions=commands,events=events,placements=placements,
        public_base=visual,captures=dict(sense.count),changed_optical=changes,optical_usage=dict(learned.ticks),
        archived_even_rgb_digest=sense.K.hexdigest(),verified_original_public_prefix=True,first_changed_action=first,
        cpu_s=process_time()-start,wall_s=perf_counter()-wall,transition_cpu_s=cpu,
        transition_ms_p90=1000.*np.quantile(times,.9),physical_s=float(a.data.time),
        native_ended=done,native_cap=capped,referee=V.native_stats(events)))


def run(core):
    p=seal();model=_read(F.MODEL);V.C.worker([core])
    B=[];H=[]
    for c in p['cards']:
        i=c['ordinal'];f=F.ROOT / f'live-{i:02d}-learned.json.gz'
        old=V.filename('live','stock',i);stock=_read(old)
        if stock['id'] != c['id'] or not stock['verified_fixed_even_and_disabled_physical']:
            raise ValueError('Not matched frozen physical stock')
        if f.exists():
            z=_read(f)
            pinned=z['protocol_sha256'] == _hash(PROTOCOL) or (i==0 and z['protocol_sha256']==_hash(REGISTERED))
            if not pinned or z['id'] != c['id'] or z['matched_stock_sha256']!=_hash(old):
                raise ValueError('Previous acquired row has different provenance')
        else:
            z=play(c,model,stock)
            z.update(protocol_sha256=_hash(PROTOCOL),matched_stock_sha256=_hash(old));_write(f,z)
        print('TT538',i,c['id'],stock['referee']['near'],z['referee']['near'],
              len(z['changed_optical']),z['first_changed_action'],flush=True)
        B.append(stock);H.append(z)
    R=V.compare_live(B,H)
    R.update(protocol_sha256=_hash(PROTOCOL), archived_stock=True,
             total_transition_cpu_s=sum(z['transition_cpu_s'] for z in H),receive_inference_counts=[
             len(z['changed_optical']) for z in H],control_clocks=[sum(len(z['actions']) for z in q) for q in (B,H)],
             camera_exposures=[{k:sum(z['captures'].get(k,0) for z in q) for k in ('rendered_0','rendered_1')} for q in (B,H)],
             native_caps=[z['id'] for z in H if z['native_cap']])
    _write(RESULT,R)
    return R


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--core',type=int,default=2)
    run(p.parse_args().core)
