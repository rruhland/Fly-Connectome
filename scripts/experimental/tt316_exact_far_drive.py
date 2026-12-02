"""Scoped exact one-worker optimization of repeated far paddle reference computations."""
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack, closing, contextmanager, nullcontext
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt278_fresh_cell_transfer as stock
from . import tt29_partner as partner, tt253_native_bounce as native
from . import tt289_wide_runtime as review
from .tt54_training_speedups import enabled as previous
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt316_exact_far_drive')
PLAN=ROOT/'protocol.json'
ARCHIVE=stock.ROOT/'after.json.gz'
IDS=(10969,11500)
CAP=240
BANK=stock.BANKS['after']
ENGINE=stock.GAME.prior.mpc
SOURCE=partner._drive


class StrokeMemo:
    """A bounded cache of reference tuples, not a fit or integration approximation."""
    def __init__(self):
        self.stroke=None
        self.positions={}
        self.evaluated=0
        self.references=0

    def select(self,stroke):
        if self.stroke is not stroke:
            self.stroke=stroke
            self.start=stroke.start
            self.orientation=stroke.orientation
            self.positions.clear()
        return self

    def translation(self,now):
        self.references+=1
        if now not in self.positions:
            self.evaluated+=1
            self.positions[now]=self.stroke.translation(now)
            if len(self.positions)>6:
                del self.positions[next(iter(self.positions))]
        # The reviewed stock driver reads these arrays and never mutates them.
        return self.positions[now]

    def __call__(self,force,q,v,now,dt,stroke,home,home_quat):
        if type(stroke) in (partner.Stroke,partner.ShortStroke):
            return SOURCE(force,q,v,now,dt,self.select(stroke),home,home_quat)
        return SOURCE(force,q,v,now,dt,stroke,home,home_quat)


@contextmanager
def memoized(inst=None):
    """No default change. Only reviewed concrete far drive applied in this scope."""
    if partner._drive is not SOURCE:
        raise ValueError('Do not patch over another far drive')
    if inst is None:
        inst=StrokeMemo()
    with patch.object(partner,'_drive',inst):
        yield inst


def seal():
    if PLAN.exists():
        d=_read(PLAN)
        if any(_hash(Path(p))!=h for p,h in d['pinned'].items()):
            raise ValueError('Reviewed performance workload changed')
        return d
    x=_read(ARCHIVE); p=stock.checked(); assert x['cards']==p['assessment']
    cases=[]
    for id in IDS:
        i=next(i for i,c in enumerate(x['cards']) if c['id']==id)
        cases.append(dict(id=id,index=i,card=x['cards'][i],physics_receipt=digest_json(x['rows'][i]['events'])))
    paths=(ARCHIVE,stock.PLAN,BANK,BANK.with_suffix('').with_suffix('.npz'),Path(partner.__file__),
           Path(stock.opponent.__file__),stock.opponent.ATLAS,stock.opponent.ROUTES,
           Path(stock.opponent.old.__file__),Path(native.__file__),Path(stock.GAME.__file__),
           review.ROOT/'stock-profile-receipt.json')
    d=dict(schema='tt316-one-worker-exact-drive-v1',cases=cases,pinned={str(x):_hash(x) for x in paths},
           decision='Try only repetition in the far driver shared by real movement and native candidate-body verification. '
           'No cut to time, rows, horizon, court, camera or native physics. Exact outputs and time must qualify before adoption.',
           cheap_gate='Run the two exact complete archived issued action tapes (no near search or camera) in warm ABBA order. '
           'Measure aggregate far drive share and its saved CPU independently. A whole-point savings projection below ~4% '
           'on the reviewed 10969 workload does not by itself justify expensive full test. Do not claim these as whole-loop times.',
           full_gate='If warranted use two measured warm passes in each role on both known complete live workloads and equal entrance banks. '
           'Require byte-identical issued commands, entire events, placements, search order, referee scores, saved memory and RGB/public outputs. '
           'Only one worker. A gain must be clear in pooled process and wall times without relying on a smaller workload.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,d);return d


def cpu(fn,*a,**kw):
    t=(process_time(),perf_counter())
    out=fn(*a,**kw)
    return out,process_time()-t[0],perf_counter()-t[1]


def cheap_case(a,c,row,mode):
    memo=StrokeMemo()
    if mode=='compiled':
        from .tt316_native_driver import Driver
        run=Driver()
        if run.native is None:
            raise RuntimeError('Cannot compile or load exact far-drive candidate')
    else:
        run=memo if mode=='memo' else SOURCE
    numbers={'drive':0.,'active_drive':0.,'active_calls':0,'home_calls':0}
    h=sha256()
    def timed(force,q,v,now,dt,stroke,home,quat):
        real=stroke is not None
        t=process_time()
        run(force,q,v,now,dt,stroke,home,quat)
        spent=process_time()-t
        numbers['drive']+=spent
        numbers['active_drive']+=spent if real else 0.
        numbers['active_calls' if real else 'home_calls']+=1
        h.update(force.tobytes())
    def traverse():
        a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed'])
        for cmd in row['actions']:
            a.exchange(cmd,ENGINE.FAR_COMMAND)
    with patch.object(partner,'_drive',timed):
        _,work,wall=cpu(traverse)
    if digest_json([a.events,a.point_placements(),audit(a.events,opening_side=1)])!=digest_json(
        [row['events'],row['placements'],row['score']]):
        raise ValueError('A driver operation changed actual point physics')
    return dict(case=c['id'],mode=mode,cpu_s=work,wall_s=wall,**numbers,drive_sha256=h.hexdigest(),
                reference_requests=memo.references,distinct_evaluations=memo.evaluated,
                compiled_calls=getattr(run,'fast_calls',0),fallback_calls=getattr(run,'fallback_calls',0),
                controls=len(row['actions']),event_sha256=digest_json(a.events))


def probe(variant='memo'):
    p=seal(); x=_read(ARCHIVE);out=[]
    with previous(),native.enabled(),centered(x['ready']),closing(stock.opponent.arena()) as a:
        for v in p['cases']:
            j=v['index'];c=x['cards'][j];r=x['rows'][j]
            cheap_case(a,c,r,'stock')
            seq=('stock',variant,variant,'stock') if len(out)==0 else (variant,'stock','stock',variant)
            block=[cheap_case(a,c,r,k) for k in seq]
            if len({s['drive_sha256'] for s in block})!=1:
                raise ValueError('Repeated driver changed signed force bytes')
            out.extend(block)
            print(v['id'],[(r['mode'],round(r['cpu_s'],3),round(r['drive'],3),r['reference_requests'],r['distinct_evaluations'])
                           for r in block],flush=True)
    path='issued-tape-probe.json' if variant=='memo' else 'compiled-issued-tape-probe.json'
    _write(ROOT/path,dict(protocol=_hash(PLAN),runs=out,workload='full physical tape only. No real RGB/near candidate work.'))
    return out


class OpticalTape:
    """Capture bytes actually consumed by the actor. Never acquire extra frames."""
    def __init__(self):
        self.rgb, self.optics=sha256(),sha256()
        self.frames, self.ticks, self.valid=0,0,0
        self.cost=np.zeros(2)

    def add(self,hash_,*values):
        t=process_time(),perf_counter()
        for v in values:
            hash_.update(b'none' if v is None else v.tobytes())
        self.cost+=np.asarray([process_time()-t[0],perf_counter()-t[1]])

    def capture(self,fn):
        def capture():
            f=fn()
            self.add(self.rgb,f['left'],f['right'])
            self.frames+=1
            return f
        return capture

    def observe(self,fn):
        def observe(eye,tick,frames,q):
            x=fn(eye,tick,frames,q)
            if tick!=self.ticks:
                raise ValueError('Native optical sequence was not complete')
            self.add(self.optics,q,x)
            self.ticks+=1
            self.valid+=x is not None
            return x
        return observe


def full_case(card, role, scratch, *, audit_optics=True):
    from .tt316_native_driver import enabled
    root=Path(scratch)
    p=root/'point-plan.json'; result=root/'point-out.json.gz'; notes=[]
    _write(p,dict(practice=[card]))
    engine=ENGINE.play
    source=_read(BANK)

    def play(*a,**kw):
        tape=OpticalTape()
        cam=a[1]
        with ExitStack() as s:
            if audit_optics:
                s.enter_context(patch.object(cam,'capture',tape.capture(cam.capture)))
                s.enter_context(patch.object(ENGINE,'observed',tape.observe(ENGINE.observed)))
            row,tc,tw=cpu(engine,*a,**kw)
        if audit_optics and (tape.ticks!=len(row['actions']) or tape.frames!=(tape.ticks+1)//2):
            raise ValueError('Did not observe every native visual tick')
        if not getattr(cam,'hardware',None) or not a[10].continuation:
            raise ValueError('Need the existing packed stereo and native continuation')
        notes.append(dict(cpu_s=tc,wall_s=tw,audit_cpu_s=tape.cost[0],audit_wall_s=tape.cost[1],
                          camera=type(cam).__name__,size=[a[0].width,a[0].height],
                          frames=tape.frames,optical_ticks=tape.ticks,optical_values=tape.valid,
                          rgb_sha256=tape.rgb.hexdigest(),optic_encoder_sha256=tape.optics.hexdigest()))
        return row

    args=Namespace(n=1,mode='live',deck='practice',cap=CAP,feeds=stock.train.FEEDS,resume=False)
    with enabled() if role=='compiled' else nullcontext() as drive:
        if drive is not None and drive.native is None:
            raise RuntimeError('Need reviewed compiler and exact driver library')
        with patch.object(stock.GAME,'full',stock.opponent),patch.object(ENGINE,'play',play):
            _,tc,tw=cpu(stock.GAME.evaluate,args,BANK,p,result,'full',stock.ContinuePlayer)
    x=_read(result)
    if len(notes)!=1 or len(x['rows'])!=1 or x['cards']!=[card] or x['ready']!=source['ready']:
        raise ValueError('Unexpected ordinal, setup, or point roster')
    row=x['rows'][0]
    if row['memory']['before']!=source['rows'][-1]['memory']['after']:
        raise ValueError('Did not use the declared live training entrance')
    bank=result.with_suffix('').with_suffix('.npz')
    if x['checkpoint_sha256']!=_hash(bank):
        raise ValueError('Saved ordinary motor bank does not match returned provenance')
    receipts=notes[0]
    receipts.update(case=card['id'],mode=role,course_cpu_s=tc,course_wall_s=tw,
                    controls=len(row['actions']),score=row['score'],natural=row['events'][-1]['kind']=='point',
                    credited=row['planner'].get('credited_fragments',0),
                    compiled_calls=drive.fast_calls if drive else 0,fallback_calls=drive.fallback_calls if drive else 0,
                    exact=review.stable(row)|{'bank':_hash(bank),
                          'far_plan':digest_json(row['tt243']['far_plan'])})
    if audit_optics:
        receipts['exact'].update(rgb=receipts['rgb_sha256'],optics_encoder=receipts['optic_encoder_sha256'])
    return receipts


def full():
    p=seal()
    if not (ROOT/'compiled-issued-tape-probe.json').exists():
        raise ValueError('Complete the exact physical-force and economic probe first')
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT',
                                             'OPENBLAS_NUM_THREADS','LP_NUM_THREADS')):
        raise ValueError('Measure normal one-worker work only')
    out=ROOT/'full-live.json'
    from . import tt316_native_driver as driver
    if driver.kernel() is None:
        raise RuntimeError('Native driver cannot be built on this host')
    def run(card,role,*,audit_optics):
        with TemporaryDirectory(prefix='tt316-full-live-') as tmp:
            return full_case(card,role,tmp,audit_optics=audit_optics)
    base=dict(protocol_sha256=_hash(PLAN),drive_probe_sha256=_hash(ROOT/'compiled-issued-tape-probe.json'),
           source_sha256={q.name:_hash(q) for q in (Path(__file__),Path(driver.__file__),
                           Path(__file__).with_suffix('.cpp'))},
           complete=False, warmups=[],runs=[],
           accept='Exact paired outputs, lower pooled CPU and wall each at least 3%, and positive CPU on both case averages. '
                  'Use within-point clocks excluding separately timed hashing only.')
    r=_read(out) if out.exists() else base
    if r['complete']:
        raise ValueError('Do not overwrite a completed full-game measure')
    if any(base[k]!=r[k] for k in ('protocol_sha256','drive_probe_sha256','accept')) or any(
            base['source_sha256'][k]!=r['source_sha256'][k] for k in
            ('tt316_native_driver.py','tt316_exact_far_drive.cpp')):
        raise ValueError('Do not resume with a changed adapter, kernel, or benchmark protocol')
    for i,v in enumerate(p['cases']):
        c=v['card']
        if len(r['warmups'])>i:
            warm=r['warmups'][i]
        else:
            warm=run(c,'stock',audit_optics=False)
            r['warmups'].append(warm)
        if not warm['natural']:
            raise ValueError('Workload must have a complete natural finish')
        modes=('stock','compiled','compiled','stock') if i==0 else ('compiled','stock','stock','compiled')
        block=[result for result in r['runs'] if result['case']==c['id']]
        if tuple(s['mode'] for s in block)!=modes[:len(block)]:
            raise ValueError('Cannot resume out of the preregistered measurement order')
        for role in modes[len(block):]:
            result=run(c,role,audit_optics=True)
            if not result['natural'] or result['exact']|warm['exact']!=result['exact']:
                raise ValueError('Warmup gameplay differs from measured full game')
            if block and result['exact']!=block[0]['exact']:
                bad=[k for k in result['exact'] if result['exact'][k]!=block[0]['exact'][k]]
                raise ValueError(f'Complete action, event, observation or learning divergence: {bad}')
            result['harness_sha256']=base['source_sha256'][Path(__file__).name]
            block.append(result)
            r['runs'].append(result)
            _write(out,r)
            print(c['id'],role,[round(result[f],3) for f in ('cpu_s','wall_s','audit_cpu_s','course_cpu_s')],
                  result['score']['learner'],result['credited'],result['compiled_calls'],flush=True)
    if not any(x['credited']>0 for x in r['runs']):
        raise ValueError('Need a live benchmark with actual learning, not just equal frozen banks')
    def summary(rows):
        v={}
        for mode in ('stock','compiled'):
            subset=[s for s in rows if s['mode']==mode]
            v[mode]={k:mean(s[k+'_s']-s['audit_'+k+'_s'] for s in subset) for k in ('cpu','wall')}
        v['gain_pct']={k:100*(v['stock'][k]-v['compiled'][k])/v['stock'][k] for k in ('cpu','wall')}
        return v
    r['by_case']={str(i):summary([s for s in r['runs'] if s['case']==i]) for i in IDS}
    r['pooled']=summary(r['runs'])
    r['accepted']=(min(r['pooled']['gain_pct'].values())>=3 and
                   all(c['gain_pct']['cpu']>0 for c in r['by_case'].values()))
    r['complete']=True
    _write(out,r)
    print('full-live',r['pooled'],r['accepted'],flush=True)


if __name__=='__main__':
    methods={'seal':seal,'probe':probe,'compiled-probe':lambda:probe('compiled'),'full':full}
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=methods)
    methods[p.parse_args().stage]()
