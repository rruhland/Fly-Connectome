"""Local negative credit for actually issued descendants of earned motor roots."""
from collections import deque
from functools import lru_cache
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np

from . import tt198_reused_motion_credit as parent
from . import tt38_joint_mpc as mpc
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt209_action_local_credit')
PLAN = ROOT/'protocol.json'
START = parent.ROOT/'live.json.gz'
CACHE = parent.ROOT/'earned-reuse.json'
BASE = Path('artifacts/tt204_confirmed_reuse_outcomes/actual.json.gz')
ASSIGN = BASE.parent/'protocol.json'
K = 3
ACTION_RMS, ACTION_MAX = .12, .30
BODY_MAX, LAG_MAX = .20, .10
TTL = 48
SEARCH_HASH = '3f8d69065ff59562b00c7d6b1ade67db6729c1c39fbcc1038309eebccee25090'
STOCK_MPC = mpc.MPC


def rates(goals, reference, limits, offset=0):
    stride, lo, hi = limits
    ref = reference.copy()
    result = []
    if offset < 0 or offset+K > len(goals):
        return None
    for target in goals[offset:offset+K]:
        u = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        result.append(u[:5].copy())
        ref = np.clip(ref+stride*u,lo,hi)
    return np.asarray(result)


def close_actions(actual, expected):
    if expected is None or np.shape(actual)!=(K,5):
        return False, None, None
    delta = np.asarray(actual)-expected
    rms, peak = float(np.sqrt(np.mean(delta*delta))), float(np.max(abs(delta)))
    return rms<=ACTION_RMS and peak<=ACTION_MAX, rms, peak


class LocalUses(parent.Uses):
    def __init__(self, previous=(), extra=()):
        super().__init__(previous)
        self.extra = deque(extra,maxlen=parent.CAPACITY)
        self.extra_reads = []

    def select(self, candidates, key, limit):
        baseline, ids = super().select(candidates,key,limit)
        if not self.extra:
            return baseline,ids
        matches=[]
        for item in self.extra:
            motion=item['motion']
            if motion not in ids[2:]:
                continue
            delta=key-np.asarray(item['query'])
            distance=float(np.linalg.norm(delta))
            if (distance>2.5 or np.max(abs(delta[6:11]*mpc.OPEN_NORM[6:11]))>BODY_MAX or
                np.max(abs(delta[11:16]*mpc.OPEN_NORM[11:16]))>LAG_MAX):
                continue
            i=ids.index(motion)
            predicted=rates(candidates[i][0],self.reference,self.limits)
            yes,rms,peak=close_actions(item['actual_rates'],predicted)
            if yes:
                matches.append((item,distance,rms,peak))
        if not matches:
            return baseline,ids
        scores=np.arange(len(ids),dtype=float)
        utility={}
        for motion,previous,paid in self.labeled_history():
            if motion not in ids[2:]:
                continue
            distance=float(np.linalg.norm(key-previous))
            if distance>2.5:
                continue
            weight=np.exp(-.5*(distance/1.25)**2)
            utility[motion]=utility.get(motion,0.)+weight*(1. if paid else -2.)
        for item,distance,rms,peak in matches:
            motion=item['motion']
            utility[motion]=utility.get(motion,0.)-2.*np.exp(-.5*(distance/1.25)**2)
        for i in range(2,len(ids)):
            scores[i]-=np.clip(2.8*utility.get(ids[i],0.),-4.,4.)
        order=list(range(min(2,len(ids))))+list(2+np.argsort(scores[2:],kind='stable'))
        chosen=order[:limit]
        self.extra_reads.append(dict(query=key.tolist(),weighted=[dict(motion=v['motion'],source=v['issued_tick'],
            distance=d,action_rms=r,action_max=m) for v,d,r,m in matches],
            baseline=[int(i) for i in baseline],chosen=[int(i) for i in chosen],
            changed=chosen!=baseline))
        return chosen,ids


def derived(origin, operation, shift=0):
    if origin is None:
        return None
    return dict(origin,offset=origin['offset']+shift,chain=origin['chain']+[operation])


@lru_cache(maxsize=1)
def rooted_search():
    """Add provenance only to reviewed ordinary search; preserve numerical code."""
    from hashlib import sha256
    source=dedent(getsource(STOCK_MPC.search))
    if sha256(getsource(STOCK_MPC.search).encode()).hexdigest()!=SEARCH_HASH:
        raise ValueError('Unreviewed stock search; do not infer derivative ancestry')
    changes=[
        ('source = ["field"]','source = ["field"]\n    parents = [None]'),
        ('source.append("warm")','source.append("warm")\n        parents.append(derived(self.origin,"warm",tick-self.tick))'),
        ('source.append("credited" if online else "demo")',
         'source.append("credited" if online else "demo")\n        parents.append(dict(motion=parent.signature(seq),root=seq.copy(),offset=0,chain=["credited"]) if online else None)'),
        ('source.append("pupil_rollin")','source.append("pupil_rollin")\n        parents.append(None)'),
        ('source.extend([source[i] + "_transport"] * 2)',
         'source.extend([source[i] + "_transport"] * 2)\n            parents.extend([derived(parents[i],"transport"),derived(parents[i],"face_transport")])'),
        ('anchor = seeds[i]','anchor = seeds[i]\n        parent_index = i'),
        ('anchor = goals[len(seeds) + ((len(goals) + tick) % (len(goals) - len(seeds)))]',
         'anchor = goals[len(seeds) + ((len(goals) + tick) % (len(goals) - len(seeds)))]\n            parent_index = len(seeds) + ((len(goals) + tick) % (len(goals) - len(seeds)))'),
        ('goals.append(structured(sample, noise, .72))',
         'goals.append(structured(sample, noise, .72))\n        parents.append(derived(parents[parent_index],"sample"))'),
        ('source.extend(["refine"] * len(extra))',
         'source.extend(["refine"] * len(extra))\n        parents.extend([derived(parents[int(i)],"refine") for i in elite for _ in range(3)])'),
        ('self.best = goals[choice]',
         'self.best = goals[choice]\n            self.capture_origin(parents[choice],tick,x,q,reference,self.best,source[choice])'),
        ('self.best = base + .52 * np.clip(goals[chosen] - base, -.40, .40)',
         'self.best = base + .52 * np.clip(goals[chosen] - base, -.40, .40)\n            self.capture_origin(derived(parents[chosen],"preparation"),tick,x,q,reference,self.best,source[chosen])'),
    ]
    for old,new in changes:
        if source.count(old)!=1:
            raise ValueError('Ambiguous provenance injection: '+old)
        source=source.replace(old,new)
    namespace=dict(vars(mpc),derived=derived,parent=parent)
    exec(compile(source,str(Path(__file__))+':reviewed_search','exec'),namespace)
    return namespace['search']


class Player(parent.Player):
    table=LocalUses

    def __init__(self,*args,extra_examples=(),**kwargs):
        # Parent initializes and wraps the exact ordinary prior lookup/credit.
        super().__init__(*args,**kwargs)
        self.uses.extra.extend(extra_examples)
        a=self.engine.twin
        axes=self.engine.actuators
        self.credit_limits=(a._joint_increments[axes]*self.engine.predict.micro,
            a._joint_low[axes],a._joint_high[axes])
        self.uses.limits=self.credit_limits
        self.instrumented=rooted_search()

    def begin(self):
        super().begin()
        self.origin=None
        self.pending=None
        self.eligible=None
        self.extended_trace=[]
        self.extra_read_start=len(self.uses.extra_reads)
        self.control_tick=0

    def search(self,*args):
        with patch.object(STOCK_MPC,'search',self.instrumented):
            return super().search(*args)

    def retrieve(self,x,q,reference,limit):
        self.uses.reference=reference.copy()
        return super().retrieve(x,q,reference,limit)

    def capture_origin(self,origin,tick,x,q,reference,chosen,family):
        self.origin=origin
        self.pending=None
        self.eligible=None
        log=dict(tick=tick,family=family,motion=None if origin is None else origin['motion'],
            ancestry=[] if origin is None else origin['chain'],offset=None if origin is None else origin['offset'],
            acquired_three=False,similar=False)
        self.extended_trace.append(log)
        if origin is None:
            return
        self.pending=dict(tick=tick,goals=chosen,origin=origin,query=mpc.query(x,q,reference),
            ref=reference.copy(),actual=[],expected=rates(origin['root'],reference,self.credit_limits,origin['offset']),
            log=log)

    def step(self,tick,eye,x,q,reference,base):
        self.control_tick=tick
        answer=super().step(tick,eye,x,q,reference,base)
        pending=self.pending
        if pending is not None and len(pending['actual'])<K:
            elapsed=tick-pending['tick']
            if (elapsed!=len(pending['actual']) or self.best is not pending['goals'] or
                not np.array_equal(answer,self.best[elapsed])):
                pending['log']['interrupted']=True
                self.pending=None
            else:
                stride,lo,hi=self.credit_limits
                actual=np.clip((np.clip(answer,lo,hi)-reference)/stride,-.8,.8)[:5]
                pending['actual'].append(actual.copy())
                if len(pending['actual'])==K:
                    yes,rms,peak=close_actions(pending['actual'],pending['expected'])
                    yes=bool(yes and np.max(np.abs(pending['actual']))>=.05)
                    pending['log'].update(acquired_three=True,similar=yes,action_rms=rms,action_max=peak)
                    self.diag['rooted_three_command']+=1
                    if yes:
                        self.eligible=pending
                        self.diag['rooted_similar_command']+=1
        return answer

    def credit(self,paid):
        direct=self.used is not None
        super().credit(paid)
        candidate=self.eligible
        if not paid and not direct and candidate is not None and 0<=self.control_tick-candidate['tick']<=TTL:
            o=candidate['origin']
            item=dict(motion=o['motion'],query=candidate['query'].tolist(),paid=False,
                actual_rates=np.asarray(candidate['actual']).tolist(),root_rates=candidate['expected'].tolist(),
                root_goals=o['root'].tolist(),reference=candidate['ref'].tolist(),
                issued_tick=candidate['tick'],credit_tick=self.control_tick,ancestry=o['chain'],offset=o['offset'],
                acquisition_action_rms=candidate['log']['action_rms'],acquisition_action_max=candidate['log']['action_max'])
            self.uses.extra.append(item)
            note=next(n for n in reversed(self.notes) if n['tick']==candidate['tick'])
            note['extended_negative']=item
            self.diag['extended_negative']+=1
        if not paid:
            self.diag['actual_miss_callbacks']+=1
            self.diag['miss_direct_labels']+=int(direct)
            self.diag['miss_without_eligible_local_root']+=int(not direct and candidate is None)
            self.diag['miss_stale_local_root']+=int(not direct and candidate is not None and self.control_tick-candidate['tick']>TTL)
        self.eligible=None
        self.pending=None


def extras(rows):
    return [note['extended_negative'] for row in rows for note in row['searches'] if 'extended_negative' in note]


def coverage():
    result={}
    for path in (START,BASE):
        doc=_read(path)
        misses=[]
        labels=parent.examples(doc['rows'])
        for index,row in enumerate(doc['rows']):
            for offer in row['placements']['delivered']:
                if not offer.get('near_bounce') or offer['near_landed']:
                    continue
                begin=offer['far_contact']['step']
                end=(offer.get('near_contact') or {}).get('step',row['events'][-1]['step'])
                notes=[n for n in row['searches'] if begin<=n['tick']<=end and (n.get('chosen') or n.get('prepare'))]
                family=None if not notes else notes[-1].get('chosen') or notes[-1].get('prepare')
                misses.append(dict(slot=index,id=doc['cards'][index]['id'],leg=offer['leg'],last_selected_family=family))
        result[str(path)]=dict(sha256=_hash(path),games=len(doc['rows']),actual_misses=len(misses),
            direct_positive=sum(v['paid'] for v in labels),direct_negative=sum(not v['paid'] for v in labels),
            missing_negative_count=len(misses)-sum(not v['paid'] for v in labels),cases=misses)
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(ROOT/'archive-coverage.json',dict(data=result,
        limit='Archived selected-family strings indicate potential coverage only. Exact earned ancestor, own currentbody and actually issued threecommand similarity require native causal replay/logging; family names are not used as lineage labels.'))
    print({k:{n:v[n] for n in ('games','actual_misses','direct_positive','direct_negative')} for k,v in result.items()})


def seal():
    if PLAN.exists():
        raise FileExistsError('Fixed protocol already sealed')
    baseline=_read(BASE)
    assignment=_read(ASSIGN)
    if len(baseline['rows'])!=24 or baseline['cards']!=assignment['practice']:
        raise ValueError('Need complete unchanged TT204 actual course')
    if baseline['rows'][0]['memory']['before']!=_read(START)['rows'][-1]['memory']['after']:
        raise ValueError('Nonidentical actual start')
    files=[START,START.with_suffix('').with_suffix('.npz'),CACHE,BASE,ASSIGN,Path(__file__),
        Path(__file__).with_name('tt209_native_credit.py'),
        Path(mpc.__file__),Path(parent.__file__),parent.course.campaign.stream.learner.course.OPTIC]
    rooted_search()
    _write(PLAN,dict(schema='tt209-local-issued-descendant-negative-v1',sources={str(p):_hash(p) for p in files},
        practice=assignment['practice'],starting_extra=[],k=K,action_rms=ACTION_RMS,action_max=ACTION_MAX,
        body_max=BODY_MAX,lag_max=LAG_MAX,ttl=TTL,extra_capacity=parent.CAPACITY,nice=5,
        rule='ExactTT198after24 motor/true serial/direct outcome history; extra-negative table begins empty. First24 preassignedTT204 streams, allcomplete physical games, standard240cap andsame28candidatebudget. Native purelineage instrumentation must exactlyreproduce firstfullTT204 point before additionalreadout canact. Trace effective parent through warm/transport/sample/refine/preparation, never family-nameguess. Preserve allparentdirect paid/failedlabels and motorupdates. A newnegative maycomeonly fromactualterminalmiss lackingparentdirectlabel, currentlastissuedearnedrootdescendant with3consecutive actualearly positioningcommands, RMS<=.12andmax<=.30 vsoriginalancestorfromsameownreference, <=48controlsold, nointervening acceptedunrootedbranch. Bind onlyrootid,currentpublicquery,actuallyissued3commands andprovenance. RerankwithsameTT198weights/radius2.5andclosest2protected, additionallymaxqdelta.20rad/maxlagdelta.10rad/actionRMS.12/max.30; no eligibleadditionalhistory returnsliteralparentselection. No extra candidate, rollout, truth, future sensor, target or gameid. Eachconditioncarriesownpaidmotormemory andtrueoutcomesafterdivergence. Primary historicalTT204actual hasidenticalstart; noordinarydifferentbankcontrol. Firstpointcanbechargedonceasbothparityandcoursefirstpoint becauseadditionalmemoryemptyuntilitsfirstterminalmiss. PauseafteritforCPUqueue. Runall24withoutscoreselection onceparitypasses. Newtrue0to1requiresindependentnativepaid+answeredproof; onlyifwholecourseactuallyimproves then comparecoarse/globalnegativeassignmentonimplicatedsame-startforks. Source/archiveauditcostandallnativecontrols/clocksretained; no serialgain/radiussweep. One nice5worker; fullcourse<=650CPU/1800wall checkedbetweenpoints, incompleteisnotqualified.'))
    print('sealed',_hash(PLAN))


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser();p.add_argument('stage',choices=('coverage','seal'))
    globals()[p.parse_args().stage]()
