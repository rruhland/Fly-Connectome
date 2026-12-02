"""One physically exercised candidate contrast per ordinary practice game, no learning or held claims."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt287_ordinary_cell_learning as normal, tt297_frozen_reproduction as reference
from . import tt301_rotated_releases as rotated, tt302_original_stereo_replay as optics
from . import tt305_weak_choice_calibration as check
from .tt109_course_gzip import CourseGzip
from .tt120_native_continuation import ContinuePlayer
from .tt19_view_full_game import digest_json
from .tt286_expanded_flight_audit import replay
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write

ROOT = check.ROOT
PLAN = ROOT/'practice-protocol.json'
SOURCE=reference.BANKS['fifo']
N=6
CAP=240
SEED=305120226
ROLES=('incumbent','random_alternative')


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['hashes'].items()):
            raise ValueError('A sealed physical source or choice rule changed')
        return p
    study=check.seal(); result=ROOT/'public-fit-results.json'
    if _read(result)['plan_sha256']!=_hash(check.PLAN) or _read(result)['eligible_action_proof']:
        raise ValueError('Not a qualified information-collection fallback')
    rec=measured_launches(reference.FEEDS)
    _,_,old_seeds,denied,bounds,_=reference.candidate_pool()
    prior=_read(rotated.PLAN)
    denied|={c['id'] for c in reference.checked()['assessment']+prior['cards']} | {r['id'] for r in study['rows']}
    for f in normal.manifests(before=305):
        for a in reference.original.records(_read(f)):
            if a.get('id',a.get('release')) in rec:
                denied.add(a.get('id',a.get('release')))
            old_seeds.update(a[k] for k in ('seed','reply_seed') if isinstance(a.get(k),int))
    eligible=[i for i in rotated.eligible(rec,denied,bounds) if i%2==0 and i%16!=14]
    rng=np.random.default_rng(SEED)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in old_seeds:
            continue
        old_seeds.add(s)
        return s
    chosen=rng.choice(eligible,N,replace=False).tolist()
    cards=[dict(card(i,'full',j,seed()),reply_seed=seed(),opening='random',profile='reach')
           for j,i in enumerate(chosen)]
    pins=(Path(__file__),check.PLAN,result,rotated.PLAN,reference.FEEDS,SOURCE,normal.weights(SOURCE),
          normal.opponent.ATLAS,normal.opponent.ROUTES,Path(normal.opponent.__file__),Path(optics.__file__))
    p=dict(schema='tt305-sealed-native-weak-slate-practice-v1',seed=SEED,assessment=cards,
           selected={str(i):rotated.rotate(rec[i]) for i in chosen},
           exact_measurement_sha256={str(i):digest_json(rotated.vector(rotated.rotate(rec[i]))) for i in chosen},
           ready=prior['ready'], cap=CAP, roles=list(ROLES),
           opaque_random_tokens={str(i):int(rng.integers(0,2**30)) for i in chosen},
           family='TT301 even-original-ID rotated source stratum except i mod 16=14 reserved by TT306; no outcome or geometry screening. Exclude all earlier assignments when sealed.',
           assignment='For each of the six practice releases run two matched complete games. One uses the exact incumbent; other draws uniformly among eligible alternative already-screened roots, once at the first public weak slate. No additional native candidate query, hardware change, target, reward shaping, or learned deployment. No practice state accumulates across games.',
           eligibility='Current incumbent robustness 0/1, not within 26 ticks after a robustness-2 choice, publicly predicted precontact time .100-.350 s, another nominal legal finalist with same robustness and stock combined cost within .80, at least .35 m/s nominal exit vector contrast and .035 normalized RMS immediate 5-control contrast through stock clipping. Both physically issue ordinary accepted motor plans; all later ordinary choices allowed unchanged. No lockout or counterfactual hidden contact.',
           evidence='Actual achieved encoder contrast, fresh 30 Hz actor-selected stereo, optical deflection or through/censored, and actual exact incoming/own legal/far answered native grading. No return prediction is validated from simulated ranks alone. If no exercised distinct visible alternative, close without broadening.',
           hashes={str(s):_hash(s) for s in pins})
    _write(PLAN,p)
    print('TT305 practice',chosen,flush=True)
    return p


class Player(ContinuePlayer):
    assigned_alternative=False
    opaque_token=0

    def begin(self):
        super().begin()
        self.choice=None
        self.search_tick=-1
        self.strong_tick=-999
        self.current=None
        self.nominal_receipts={}
        self.inside_uncertainty=False
        self.weak=Counter()
        self.tap=None
        self.sights=[]
        self.exposures=[]
        self.enc=[]
        self.gates=[]
        self.eye_active=False
        self.last_gate=-999
        self.back=0

    def observe(self,tick,eye,x,q):
        tracker=eye.tracker
        if tracker is not self.tap:
            self.tap=tracker
            old=tracker.detector
            def detector(rgb,predicted):
                s=old(rgb,predicted)
                self.sights.append(None if s is None else dict(center=s.center.tolist(),radius=s.radius,
                                      clipped=s.clipped,area=s.area))
                return s
            tracker.detector=detector
        if tick%2==0 and len(self.sights)==2:
            p,e=optics.stereo_selected(self.sights,tracker.rig)
            self.exposures.append(dict(tick=tick,point=p,reprojection_px=e))
        self.sights.clear()
        self.enc.append([tick,*q.tolist(),*self.geometry.pose(q[:5])[0].tolist()])
        if x is not None and x[1]>.08 and tick-self.last_gate>=28:
            self.eye_active=False
        if x is not None and x[4]>.9:
            self.back+=1
            if self.back>=2:
                self.eye_active=False
        elif x is not None and x[4]<-.9:
            self.back=0
            if not self.eye_active and tick-self.last_gate>=28 and -1.50<x[1]<-.66:
                self.gates.append(tick);self.eye_active=True;self.last_gate=tick

    def step(self,tick,eye,x,q,reference,base):
        self.observe(tick,eye,x,q)
        return super().step(tick,eye,x,q,reference,base)

    def search(self,tick,x,q,reference,base):
        self.search_tick=tick
        self.current=(x.copy(),q.copy(),reference.copy())
        self.nominal_receipts.clear()
        return super().search(tick,x,q,reference,base)

    def trial(self,goals,*,long=False,traces=False):
        res=super().trial(goals,long=long,traces=traces)
        if long and not self.inside_uncertainty:
            loss,legal,_,summary,feedback=res
            for i,g in enumerate(goals):
                if legal[i] and feedback[i,1]>.5:
                    self.nominal_receipts[np.asarray(g).tobytes()]=(summary[i].copy(),feedback[i].copy(),float(loss[i]))
        return res

    def controls(self,g):
        a=self.engine.twin
        axes=a._arm_ids[1][2]
        stride=a._joint_increments[axes]*(a.control_dt/a.model.opt.timestep)
        lo,hi=a._joint_low[axes],a._joint_high[axes]
        ref=self.current[2].copy(); out=[]
        for r in g[:5]:
            u=np.clip((np.clip(r,lo,hi)-ref)/stride,-.8,.8)
            ref=np.clip(ref+u*stride,lo,hi)
            out.append(u)
        return np.asarray(out)

    def robust(self,goals,rank,nominal):
        self.inside_uncertainty=True
        try:
            agree,val=self.uncertainty(goals,nominal)
        finally:
            self.inside_uncertainty=False
        if self.variant=='guarded':
            val=np.where(agree==2,val,val+15.)
        incumbent=int(np.argmin(val))
        if agree[incumbent]==2:
            self.strong_tick=self.search_tick
        if self.choice is not None or self.variant!='elastic':
            return int(rank[incumbent]),int(agree[incumbent]),float(val[incumbent])
        records=[self.nominal_receipts.get(np.asarray(g).tobytes()) for g in goals]
        candidate=records[incumbent]
        reason=None
        if agree[incumbent]>1 or self.search_tick-self.strong_tick<=26:
            reason='strong_incumbent'
        elif candidate is None or not .100<=candidate[0][1]<=.350:
            reason='no_usable_slate_clock'
        if reason is not None:
            self.weak[reason]+=1
            return int(rank[incumbent]),int(agree[incumbent]),float(val[incumbent])
        base=self.controls(goals[incumbent]); options=[]
        for j,r in enumerate(records):
            if j==incumbent or r is None or agree[j]!=agree[incumbent] or val[j]>val[incumbent]+.80:
                continue
            if not .100<=r[0][1]<=.350:
                continue
            dv=float(np.linalg.norm(r[1][2:5]-candidate[1][2:5]))
            dctrl=float(np.sqrt(np.mean((self.controls(goals[j])-base)**2)))
            if dv>=.35 and dctrl>=.035:
                options.append((j,dv,dctrl))
        if not options:
            self.weak['no_comparable_distinct_finalist']+=1
            return int(rank[incumbent]),int(agree[incumbent]),float(val[incumbent])
        idx,dv,dctrl=options[int(np.random.default_rng(self.opaque_token).integers(len(options)))]
        chosen=idx if self.assigned_alternative else incumbent
        show=lambda j:dict(candidate=int(rank[j]),agreement=int(agree[j]),score=float(val[j]),
                           contact_delay_s=float(records[j][0][1]),outgoing=records[j][1][2:5].tolist(),
                           trial_patch_m=float(records[j][1][8]),trial_near_separation=records[j][1][5:8].tolist(),
                           first_five_if_not_replanned=self.controls(goals[j]).tolist())
        self.choice=dict(tick=self.search_tick,options=len(options),incumbent=show(incumbent),alternative=show(idx),
                         chosen='alternative' if chosen==idx else 'incumbent',forecast_delta_mps=dv,
                         control_rms=dctrl,observed=self.current[0].tolist(),q=self.current[1].tolist(),
                         reference=self.current[2].tolist())
        return int(rank[chosen]),int(agree[chosen]),float(val[chosen])


def tape(role):
    return ROOT/(role+'.json.gz')


def run(role):
    p=seal(); out=tape(role); prior_play=normal.MP.play
    shots={int(k):v for k,v in p['selected'].items()}
    assert set(shots)=={c['id'] for c in p['assessment']}
    def launch_data(file):
        if Path(file)!=reference.FEEDS:
            raise ValueError('Not original measured launch provenance')
        return shots
    def play(*args,**kwargs):
        a,c,m=args[0],args[7],args[10]
        m.assigned_alternative=role=='random_alternative'
        m.opaque_token=p['opaque_random_tokens'][str(c['id'])]  # No release-dependent actor features.
        row=prior_play(*args,**kwargs)
        if row['shot']!=shots[c['id']] or row['memory']['before']!=row['memory']['after']:
            raise ValueError('Practice branch unexpectedly changed a release or bank')
        row['tt305']=dict(choice=m.choice,weak=dict(m.weak),color_gate_count=len(m.gates),
                          stereo_exposures=m.exposures,encoder_blade=m.enc,gates=m.gates)
        print('TT305',role,c['id'],row['score']['learner'],row['score']['opponent'],
              None if m.choice is None else m.choice['tick'],flush=True)
        return row
    args=Namespace(n=N,mode='frozen',deck='assessment',cap=CAP,feeds=reference.FEEDS,resume=out.exists())
    old=normal.GAME.prior.drill.history.learner
    with (patch.object(normal.GAME,'full',normal.opponent),patch.object(normal.MP,'play',play),
          patch.object(normal.MP,'measured_launches',launch_data),
          patch.object(old.course,'_checkpoint_writer',lambda _a:CourseGzip())):
        normal.GAME.evaluate(args,SOURCE,PLAN,out,'full',Player)


def verify(role):
    p=seal(); d=_read(tape(role))
    if d['cards']!=p['assessment'] or len(d['rows'])!=N:
        raise ValueError('Incomplete ordinary practice run')
    with centered(p['ready']),closing(normal.opponent.arena()) as a:
        v=[replay(a,c,r) for c,r in zip(d['cards'],d['rows'],strict=True)]
    _write(ROOT/(role+'-native.json.gz'),dict(source_sha256=_hash(tape(role)),games=v))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('seal','run','verify'))
    parser.add_argument('role',choices=ROLES,nargs='?',default='incumbent');args=parser.parse_args()
    {'seal':lambda _:seal(),'run':run,'verify':verify}[args.stage](args.role)
