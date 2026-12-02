"""Credit paid motion fragments for the next actual playable return, not a predicted opponent."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt267_wing_curriculum as learn, tt268_wing_confirmation as confirmation
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card, opening_candidates
from .tt38_joint_mpc import query
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt269_consecutive_credit')
PLAN, CREDIT = (ROOT / k for k in ('protocol.json', 'credit.json'))
SOURCE = learn.PRACTICE
BUDGET, MAX_MOVE, PROTECTED = 4, 1, 2
LOCAL, REACH_BOOST, REACH_PENALTY = 2.25, 2.4, 1.6
N, SEED = 4, 269021226


def labels(row):
    """The only delayed variables are an actual delivered ball and its paid/missed result."""
    offers = row['placements']['delivered']
    finished = any(e['kind']=='point' for e in row['events'])
    paid = 0
    for i,r in enumerate(offers):
        if not r['near_landed']:
            continue
        paid += 1
        if i + 1 == len(offers):
            nxt, reason = None, 'no_actual_legal_next_ball'
        elif offers[i+1]['near_landed']:
            nxt, reason = 1, 'next_actual_ball_paid'
        elif finished:
            nxt, reason = 0, 'next_actual_ball_conceded'
        else:
            nxt, reason = None, 'next_actual_ball_unresolved'
        yield paid, i, nxt, reason
    if paid != row['score']['learner']:
        raise ValueError('Immediate payment tally changed')


def fingerprint(goals):
    return sha256(np.ascontiguousarray(goals,dtype='<f8').tobytes()).hexdigest()


def build_credit():
    source = _read(SOURCE)
    before = learn.trial.inner.stock.weights(learn.START)
    target = learn.trial.inner.stock.weights(SOURCE)
    receipts = {}
    with np.load(before,allow_pickle=False) as a, np.load(target,allow_pickle=False) as f:
        start = int(a['serial'])
        if int(f['serial']) != start + len(source['rows']):
            raise ValueError('Changed actual practice serial')
        for j,(c,r) in enumerate(zip(source['cards'],source['rows'],strict=True)):
            for own,leg,value,reason in labels(r):
                key = ('live',start+j+1,own)
                receipts[key] = dict(value=value,reason=reason,leg=leg,release=c['id'])
        available, unknown = [], 0
        for tag,x,seq in zip(map(literal_eval,f['tags']),f['states'],f['goals'],strict=True):
            if tag not in receipts:
                continue
            item = receipts[tag]
            if item['value'] is None:
                unknown += 1
                continue
            available.append(dict(motion=fingerprint(seq),context=x.tolist(),tag=list(tag),**item))
    return dict(bank_sha256=_hash(target),source_sha256=_hash(SOURCE),unknown_fragments=unknown,
                events=[dict(tag=list(k),**v) for k,v in receipts.items()],rows=available)


def seal():
    prev = learn.checked()
    context = confirmation.checked()
    train_files = [f for f in map(Path,context['pinned'])
                   if f not in (learn.FEEDS, learn.opponent.ATLAS, learn.opponent.ROUTES)
                   and f.name.endswith(('.json','.json.gz'))]
    rosters = [c for f in [*train_files,learn.PLAN,confirmation.PLAN]
               for c in learn.enumerate_cards(_read(f))]
    used = {c['id'] for c in rosters}
    used |= set(_read(learn.opponent.ATLAS)['source_releases'])
    seeds = {s for c in rosters for s in (c.get('seed'),c.get('reply_seed')) if s is not None}
    rng = np.random.default_rng(SEED)
    measured = measured_launches(learn.FEEDS)

    def shape(i):
        return tuple(v for k,v in sorted(measured[i].items()) if k!='id')

    ignored = {shape(i) for i in used if i in measured}
    remaining = []
    for i in sorted(x['id'] for x in opening_candidates(measured)):
        if i not in used and shape(i) not in ignored:
            remaining.append(i)
            ignored.add(shape(i))
    ids = rng.choice(remaining,N,replace=False)

    def seed():
        while (n:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(n)
        return n

    roster = [dict(card(int(i),'full',j,seed()),reply_seed=seed(),profile='reach',opening='random')
              for j,i in enumerate(ids)]
    tags = build_credit()
    counts = Counter(e['value'] for e in tags['events'] if e['value'] is not None)
    if min(counts[0],counts[1])<2:
        raise ValueError('Neither signed comparison is supported without completed real outcomes')
    ROOT.mkdir(parents=True,exist_ok=True)
    if CREDIT.exists() and _read(CREDIT)!=tags:
        raise ValueError('Outcome associations changed after sealing')
    if not CREDIT.exists():
        _write(CREDIT,tags)
    inputs = (Path(__file__),learn.PLAN,confirmation.PLAN,learn.FEEDS,SOURCE,learn.opponent.ATLAS,
              learn.opponent.ROUTES,Path(learn.opponent.__file__),learn.trial.inner.stock.weights(SOURCE),CREDIT)
    p = dict(schema='tt269-censored-real-second-return-credit-v1',assessment=roster,capped=240,
             seed=SEED,eligible=len(remaining),inputs={str(f):_hash(f) for f in inputs},
             label_rule='Completed TT267 trajectories paid their near motion fragments with lawful local '
                        'RGB/encoder/issued-command learning. Attach +1 only when the next actual far '
                        'legal ball is also returned, and zero for an actual next concede. No actual '
                        'next legal far ball or unresolved/capped continuation is missing evidence, never zero. '
                        'Reuse the same real motor bank in both arms; the source reactive teaching was '
                        'wing-weighted, while the independent held evaluator uses the untouched raw opponent.',
             selection='Same actor and normal robustness/geometry/contact/landing filters. Query four extra local '
                        'paid roots without any extra rollout. At most one original candidate slot may '
                        'be reassigned to a comparably ranked already-paid root for saved post-pay '
                        'continuation evidence. Protect the closest two. Do not modify references, scoring, '
                        'landing targets or opponent. Unknown labels never get negative credit.',
             readout='Four independent release- and launch-vector-disjoint raw TT263 points paired as frozen '
                     'immediate-payment stock vs frozen delayed retrieval. Count exact common flows, '
                     'legal touch vs pay, both arms and actual selected sectors. Report center exposure and '
                     'match reception difficulty before interpreting raw score or a later change in flight.',
             parameters=dict(extra_lookup=BUDGET, max_replacements=MAX_MOVE, protect=PROTECTED, locality=LOCAL,
                             positive_bonus=REACH_BOOST, negative_penalty=REACH_PENALTY))
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('New confirmation assignment changed')
    if not PLAN.exists():
        _write(PLAN,p)
    print('assigned',list(ids),'real delayed labels',dict(counts),'retained labeled rows',len(tags['rows']),flush=True)


def checked():
    p = _read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Sealed actor, native model or recorded labels changed')
    return p


class DelayedReadout:
    def __init__(self, data):
        self.by_signature = defaultdict(list)
        for r in data:
            self.by_signature[r['motion']].append((np.asarray(r['context']),r['value']))

    def bonus(self, r, state):
        seq, online = r
        if not online:
            return 0.
        policy = self.by_signature.get(fingerprint(seq), ())
        weights, values = [], []
        for ctx,value in policy:
            d = float(np.linalg.norm(ctx-state))
            if d <= LOCAL:
                weights.append(float(np.exp(-.5*(d/1.35)**2)))
                values.append(REACH_BOOST if value else -REACH_PENALTY)
        if not weights:
            return 0.
        # Bound absolute influence to one learned receipt. Repeated clip
        # fragments or duplicate goals cannot overwhelm the nominal priority.
        return float(np.dot(weights,values)/max(1.,sum(weights)))

    def choose(self, options, state, limit):
        n = min(len(options),limit)
        if n<=PROTECTED or len(options)<=n:
            return list(range(n)),None
        lift = np.asarray([self.bonus(r,state) for r in options])
        base = np.arange(len(options),dtype=float)
        priority = base-lift
        old = max(range(PROTECTED,n),key=lambda i:priority[i])
        new = min(range(n,len(options)),key=lambda i:priority[i])
        chosen = list(range(n))
        if lift[new] <= 0. or priority[old] <= priority[new]+.12:
            return chosen,None
        chosen[old] = new
        return chosen,dict(displaced=old,inserted=new,priority_gap=float(priority[old]-priority[new]),
                           delayed_weight=[float(lift[old]),float(lift[new])])


class Player(ContinuePlayer):
    def __init__(self,*a,data,**kw):
        super().__init__(*a,**kw)
        self.delayed = DelayedReadout(data)
        self.original_retrieve = self.priors.priors
        self.priors.priors = self.retrieve

    def begin(self):
        super().begin()
        self.edits = []
        self.lookup_tick = None

    def search(self,tick,x,q,reference,base):
        self.lookup_tick = tick
        return super().search(tick,x,q,reference,base)

    def retrieve(self,x,q,reference,limit):
        options = self.original_retrieve(x,q,reference,limit+BUDGET)
        order,change = self.delayed.choose(options,query(x,q,reference),limit)
        if change:
            self.diag['delayed_slate_changes'] += 1
            self.edits.append(dict(tick=self.lookup_tick,**change))
        return [options[i] for i in order]


def play(role):
    p = checked()
    out = ROOT/(role+'.json.gz')
    if out.exists() and len(_read(out)['rows']) == N:
        return
    data = _read(CREDIT)['rows']
    actor = (lambda *a,**k:Player(*a,data=data,**k)) if role=='delayed' else ContinuePlayer
    before = learn.GAME.prior.mpc.play

    def note(*a,**k):
        row = before(*a,**k)
        row['tt269_edits'] = getattr(a[10],'edits',[])
        return row

    cfg = argparse.Namespace(n=N,mode='frozen',deck='assessment',cap=p['capped'],
                             feeds=learn.FEEDS,resume=out.exists())
    with patch.object(learn.GAME,'full',learn.opponent),patch.object(learn.GAME.prior.mpc,'play',note):
        learn.GAME.evaluate(cfg,SOURCE,PLAN,out,'full',actor)


def report():
    p = checked()
    docs = {k:_read(ROOT/(k+'.json.gz')) for k in ('immediate','delayed')}
    bank = _read(SOURCE)['rows'][-1]['memory']['after']
    result = {}
    for k,d in docs.items():
        if d['cards']!=p['assessment'] or len(d['rows'])!=len(d['cards']):
            raise ValueError('Incomplete prospective pilot')
        if any(r['memory']['before']!=bank or r['memory']['after']!=bank for r in d['rows']):
            raise ValueError('An assessment updated or replaced its frozen motor bank')
        by = learn.metrics(d,False)
        by['edited_slates'] = sum(len(r['tt269_edits']) for r in d['rows'])
        by['later_core_offered'] = sum(v['leg']>0 and v['selected_sector']=='core' for r in d['rows']
                                       for v in r['placements']['delivered'])
        by['later_offers'] = sum(v['leg']>0 for r in d['rows'] for v in r['placements']['delivered'])
        result[k] = dict(sample=confirmation.distribution(d['rows']),offers=by)
    cmp = learn.pairs(docs['immediate'],docs['delayed'])
    _write(ROOT/'results.json',dict(arms=result,matched=cmp))
    print({k:(v['sample']['all_learner'],v['offers']['edited_slates']) for k,v in result.items()},cmp['by_exact_incoming'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','immediate','delayed','all','report'))
    stage = parser.parse_args().stage
    if stage == 'seal':
        seal()
    elif stage == 'report':
        report()
    elif stage == 'all':
        for role in ('immediate','delayed'):
            play(role)
        report()
    else:
        play(stage)
