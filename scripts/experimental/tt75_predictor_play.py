"""Change the forward belief while preserving the trained motor-prior input.

The ordinary tracker still feeds the direct field, temporal features and
fragment queries. The selected optical belief feeds only the private forward
predictor. Both are public camera estimates in the same world coordinates.
"""
import argparse
from pathlib import Path
from time import monotonic,process_time
from unittest.mock import patch

import numpy as np

from . import tt75_ordinary_play as tt
from . import tt75_observer_adapter as sensing
from .tt75_contact_filter import ContactFlight,ContactEstimate
from .tt91_packed_retina import CulledMonoRetina
from .tt83_observer_adapter import PublicTracker
from .tt4_transfer_trial import _read,_write,_hash

ROOT=tt.ROOT/'forward-only'


def freeze(args):
    original=_read(tt.BASELINE);design=_read(tt.tt80.PLAN)
    if args.deck=='diagnostic':
        indices=[1,25,27,29]
        cards=[original['cards'][i] for i in indices]
        role='Known diagnostic: first ordinary control plus ALL three first-offer changes from the completed32. No new holdout claim.'
    else:
        indices=list(range(32,64));cards=design['practice'][32:64]
        role='Preassigned next32 TT80 streams, unchanged releases/seeds/true uniform opponent. First8 complete games screen; complete remaining24 only if warranted. Both stock and upgraded arms start original frozen CARRY. No within-game stopping or checkpoint choice.'
    files=[Path(__file__),tt.BASELINE,tt.tt80.PLAN,tt.tt80.season.CARRY,tt.PLAN,
        Path(__file__).with_name('tt75_dense_fit.py'),Path(__file__).with_name('tt75_contact_filter.py'),
        Path(__file__).with_name('tt75_observer_adapter.py'),Path(__file__).with_name('tt91_packed_retina.py')]
    if args.kind=='contact':files.append(args.model)
    ROOT.mkdir(exist_ok=True)
    p=dict(schema='tt75_forward_belief_only_v1',practice=cards,indices=indices,kind=args.kind,
        model=str(args.model) if args.kind=='contact' else None,settings=_read(tt.PLAN)['settings'],
        sources={str(f):_hash(f) for f in files},
        scope=role+' Original-center/plain-ball/fixed cameras/cap240/budget28. Actual120Hz camera estimates affect forward prediction only. Trained motor-prior inputs and own-reward archive representation remain the original30Hz tracker. All actual actions/observations/cost are saved; no native ball state or outcome is a policy input.')
    if args.plan.exists() and _read(args.plan)!=p:raise ValueError('Do not alter a frozen forward-only course')
    _write(args.plan,p)


class StopBoundary(Exception):pass


def run(args):
    plan=_read(args.plan)
    if any(_hash(Path(f))!=h for f,h in plan['sources'].items()):raise ValueError('Changed forward-only inputs')
    started=monotonic();cpu=process_time();mpc=tt.tt80.course.mpc
    existing=_read(args.out) if args.resume else None
    diagnostic=args.deck=='diagnostic'
    completed=[0 if existing is None else len(existing['rows'])]
    start_rows=completed[0]

    class Session(sensing.ExposureSession):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);self.points=[]
            if plan['kind']=='contact':self.flight=ContactFlight(self.retina.period,plan['settings'],model=plan['model'])

        def capture(self,now):
            point,_,_=self.retina.capture(now);self.flight.ingest(now,point);self.next_image+=self.retina.period
            self.points.append(dict(time=float(now),point=None if point is None else point.tolist()))

    class PredictorOnly(tt.PARENT):
        def begin(self):
            super().begin();self.public=None;self.observations=[];self.exposures.begin()

        def step(self,tick,eye,x,q,reference,base):
            if self.public is None:self.public=PublicTracker(eye)
            now=tick*self.engine.twin.control_dt;result=self.exposures.fit(now)
            belief=self.public.update(now,x,result)
            used=self.belief_enabled and self.public.dense is not None
            note=dict(tick=tick,prior=None if x is None else x.tolist(),
                belief=None if belief is None else belief.tolist(),forward_source='upgraded' if used else 'original',
                encoders=q.tolist(),reference=reference.tolist())
            if result is not None and isinstance(result[1],ContactEstimate):
                note.update(sigma_v=result[1].sigma_v.tolist(),contact_probability=result[1].contact_probability)
            self.observations.append(note)
            # The motor prior sees x/base unchanged. Only engine.observe,
            # reached inside the ordinary parent step, receives the new belief.
            return super().step(tick,self.public if used else eye,x,q,reference,base)

    rank=tt.tt80.season.fresh.shot.Coverage(_read(tt.tt80.season.fresh.RISK))
    def make(*a,**kw):return PredictorOnly(*a,coverage=rank,**kw)

    def play(*pos,**kw):
        if completed[0]>=args.stop_after:raise StopBoundary()
        index=completed[0];arena=mpc.arena();wide,rig,stride,low,high=mpc.resources(arena)
        pos=(arena,wide,rig,stride,low,high,*pos[6:]);model=pos[10]
        model.belief_enabled=not args.disabled;model.exposures=Session(arena,rig,wide,plan['settings'])
        try:
            row=tt.ORDINARY(*pos,**kw)
            row['forward_observer']=dict(model.exposures.stats(),counts=model.public.counts,
                decisions=model.observations,public_points=model.exposures.points,enabled=model.belief_enabled)
            if diagnostic:
                old=_read(tt.BASELINE)['rows'][plan['indices'][index]]
                same=np.array_equal(np.asarray(row['actions']),np.asarray(old['actions']))
                events=tt.held.school.digest_json(row['events'])==tt.held.school.digest_json(old['events'])
                row['archived_parent']=dict(returns=old['score']['learner'],commands_exact=same,events_exact=events)
                if args.disabled and not (same and events):
                    _write(ROOT/'disabled-failure.json.gz',row)
                    raise ValueError('Passive observer changed the stock actor')
            completed[0]+=1
            print('forward',index,plan['indices'][index],row['score']['learner'],
                'stock' if args.disabled else plan['kind'],model.public.counts,flush=True)
            return row
        finally:
            model.exposures.close()
            if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
            wide.close();arena.close()

    args.n=len(plan['practice']);args.mode='frozen';args.cap=240;args.carry=tt.tt80.season.CARRY
    args.deck='practice'
    with tt.tt80.enabled(),patch.object(sensing,'Retina',CulledMonoRetina), \
         patch.object(tt.tt80.course,'PLAN',args.plan),patch.object(mpc,'MPC',make),patch.object(mpc,'play',play):
        try:tt.tt80.course.run(args)
        except StopBoundary:pass
    data=_read(args.out);segments=data.get('execution_segments',[])
    segments.append(dict(start_rows=start_rows,end_rows=completed[0],wall_seconds=monotonic()-started,cpu_seconds=process_time()-cpu))
    data.update(forward_only_protocol_sha256=_hash(args.plan),execution_segments=segments,
                complete_assigned_course=completed[0]==len(plan['practice']),forward_only=True)
    _write(args.out,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('plan','run'))
    parser.add_argument('--deck',choices=('diagnostic','fresh'),default='diagnostic')
    parser.add_argument('--kind',choices=('dense','contact'),default='dense')
    parser.add_argument('--model',type=Path,default=tt.ROOT/'contact-learning/contact-model120-drag.json')
    parser.add_argument('--plan',type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--disabled',action='store_true');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int,default=32)
    parser.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'));args=parser.parse_args()
    args.plan=args.plan or ROOT/(args.deck+'-'+args.kind+'.protocol.json')
    args.out=args.out or ROOT/(args.deck+('-stock' if args.disabled else '-'+args.kind)+'.json.gz')
    freeze(args) if args.mode=='plan' else run(args)
