"""Re-run the two earned physical seeds, switching only after a first powered answer."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np

from . import tt432_multireturn_feedback as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt433_local_seed_learning')
PLAN=ROOT/'isolated-protocol.json'
ROLES=('seed-first-only','original-first-then-seed')
TRIALS=('6','5')
C,G,MP=t.C,t.G,t.MP
WORLD=None


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed isolated role or source')
        return p
    parent=t.enroll(); all_={r['id']:r for d in parent['practice_batches'] for r in d}
    examples={};pins=[Path(__file__),t.PLAN,t.ROOT/'starting-controls.json.gz']
    for g in TRIALS:
        f=t.ROOT/f'development-seed-g{g}.json';trial=t.ROOT/f'generation-{g}.json.gz';pins.extend((f,trial))
        d=_read(f);i=d['demonstrated_case']['id']
        examples[g]=dict(card=all_[i],weights=d['weights'],map=str(f),input=d['demonstrated_case']['same_opening_sha256'])
    ROOT.mkdir(exist_ok=True,parents=True)
    p=dict(schema='tt433-public-answer-switch',preassigned=examples,order=list(TRIALS),roles=list(ROLES),
           pins={str(f):_hash(f) for f in pins},
           design='Only in this diagnostic, switch full residual strength immediately after the first actual powered far reply '
                  'to an awarded near return. The opposite roles begin with the learned map or unmodified direct field respectively. '
                  'No reset of body, reference, ball, camera history, opponent or official referee occurs within a point. '
                  'To the original complete native point end, including the case where a switch can never happen.')
    _write(PLAN,p);return p


def worker(cores,counter):
    global WORLD
    t.world_init(cores,counter);WORLD=t.WORLD


def run_one(work):
    q,role=work;case=q['card'];a,r,actor,_,_=WORLD;cam,rig,stride,lo,hi=r;card=case['card']
    a.launch(case['shot'],card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    feed= False; started=False;own=0;far=0;switch=None;ref=actor.home.copy();start=process_time()
    commands=[];control=[];energy=[];actual_doc=[]
    w=np.asarray(q['weights']).reshape(t.SHAPE);zmap=np.zeros(t.SHAPE);actor.begin()
    for k in range(a.max_steps):
        enc=a.joints.copy();x=MP.observed(eye,k,cam.capture() if k%2==0 else None,enc)
        use=(switch is None)==(role=='seed-first-only')
        actor.w=w if use else zmap
        pre=len(actor.delta);u,_,_=actor.command(x,enc,ref,stride,lo,hi)
        commands.append(u.tolist());control.append([k,None if x is None else x.tolist(),enc.tolist(),ref.tolist(),use])
        if len(actor.delta)!=pre:energy.append([k,actor.delta[-1],use])
        obs=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        for event in obs[-1]['events']:
            if event['kind']=='legal_return':
                if event['side']==1:
                    if started:own+=1;feed=True
                    else:started=True
                elif event['side']==-1:
                    far+=1
                    if feed and switch is None:switch=k+1
            if event['kind']=='point':actual_doc.append(event)
        if obs[2] or obs[3]:break
    legal=MP.audit(a.events,opening_side=1)
    if legal['learner']!=own or legal['opponent']!=far or len(actual_doc)!=1:
        raise ValueError('A whole native switch test did not terminate and audit normally')
    landed=a.point_placements(); opening=next((v for v in landed['delivered'] if v['leg']==0),None)
    fp=C.mixed.h.arrival(a.events,opening) if opening else None
    if fp!=q['input']:raise ValueError('The demonstration op was not the identical physical incoming')
    return dict(id=case['id'],role=role,input_sha256=fp,own=own,far=far,switch_tick=switch,
                scores=legal,seconds=a.data.time,cpu_s=process_time()-start,near_actuation=energy,
                native_events=a.events,actions=commands,public_trajectory=control,placements=landed)


def isolate(cores):
    p=seal(); ctx=get_context('spawn');orig={r['id']:r for r in _read(t.ROOT/'starting-controls.json.gz')['rows']};doc={}
    with ctx.Pool(len(cores),initializer=worker,initargs=(tuple(cores),ctx.Value('i',0))) as pool:
        for seed in p['order']:
            tasks=[(p['preassigned'][seed],r) for r in p['roles']];dest=ROOT/f'isolate-g{seed}.json.gz'
            if not dest.exists():
                rows=pool.map(run_one,tasks)
                history=_read(t.ROOT/f'generation-{seed}.json.gz');origin=orig[rows[0]['id']]
                recorded=next(k for k in history['trials'][history['elite'][0]] if k['id']==origin['id'])
                first=rows[0]['switch_tick']
                if first is None or rows[0]['actions'][:first]!=recorded['actions'][:first]:
                    raise ValueError('Seed-first arm changed the exact learned prefix before switching')
                if rows[1]['switch_tick'] is None and rows[1]['actions']!=origin['actions']:
                    raise ValueError('Baseline-first arm did not preserve the baseline controls')
                _write(dest,dict(protocol=_hash(PLAN),rows=rows,original_unchanged_control=[origin['own'],origin['far']],
                                 original_learned_truncated=[recorded['own'],recorded['far']]))
            d=_read(dest)
            if d['protocol']!=_hash(PLAN):raise ValueError('Already completed isolated game belongs to a different sealed plan')
            oo=[dict(role=v['role'],own=v['own'],far=v['far'],switch_tick=v['switch_tick'],seconds=v['seconds']) for v in d['rows']]
            doc[seed]=dict(rows=oo,physical_tape=_hash(dest));print('TT433 isolate',seed,oo,flush=True)
    _write(ROOT/'isolation-results.json',dict(protocol=_hash(PLAN),seed_roles=doc))
    return doc


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('seal','isolate'));a.add_argument('--cores',type=int,nargs='+',default=[2,4]);r=a.parse_args()
    if r.run=='seal':seal()
    else:isolate(r.cores)
