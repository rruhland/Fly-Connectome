"""Randomize already earned first-receive repertoires with public delayed credit."""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt278_fresh_cell_transfer as fresh, tt279_sparse_credit as donor
from . import tt279_wing_diagnosis as native
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows

ROOT = Path('artifacts/tt282_delayed_wing_choices')
PLAN, PAIRED, RESULTS = [ROOT / k for k in ('protocol.json', 'paired-plan.json', 'results.json')]
BASE, GAME, FAR = donor.base, donor.base.lesson.GAME, donor.base.lesson.FAR
STOCK = BASE.BASE
OPTIONS = {'dose12': BASE.lesson.ROOT / 'practice-12.json.gz',
           'retained19': BASE.ROOT / 'issued-only-bank.json'}
SIDES = ('left','right')
N, N_PAIR, CAP, SEED = 24, 12, 4, 282021226
PUBLIC_X, RECEIVE_Y = .265, -1.10
MIN_RESOLVED = 4


def seals():
    witnessed = _read(donor.PROOF)['checked']
    probe = _read(donor.RESULT)
    if len(witnessed) != 2 or not all(r['answered'] for r in probe['diagnosis']['dose-12']):
        raise ValueError('Require two real previously earned routes, not replayed target tapes')
    files = list(fresh.historical_paths())
    for d in (fresh.ROOT, BASE.ROOT, Path('artifacts/tt280_short_low'),
              Path('artifacts/tt281_return_crossover')):
        files.extend(p for p in d.glob('*.json') if 'plan' in p.stem or 'protocol' in p.stem)
    historical = {str(f): _hash(f) for f in sorted(set(files))}
    denied = set(_read(FAR.ATLAS)['source_releases']) | set(_read(fresh.PLAN)['excluded_recorded_release_ids'])
    seeds = set()
    shots = measured_launches(BASE.lesson.FEEDS)
    for f in historical:
        for r in fresh.records(_read(Path(f))):
            i = r.get('id',r.get('release'))
            if i in shots:
                denied.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))

    def vector(i):
        return tuple(v for k,v in sorted(shots[i].items()) if k != 'id')

    measured = {vector(i) for i in denied if i in shots}
    available = []
    for i,r in sorted(shots.items()):
        axis = np.asarray([r[k] for k in fresh.KEYS])
        if (i in denied or vector(i) in measured or not np.all(
                (axis > fresh.BASE_LOW-fresh.MARGIN)&(axis < fresh.BASE_HIGH+fresh.MARGIN))):
            continue
        available.append(i)
        measured.add(vector(i))
    rng = np.random.default_rng(SEED)

    def next_seed():
        while (k := int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(k)
        return k

    cards = []
    for j,i in enumerate(rng.choice(available,N,replace=False)):
        flank = SIDES[j%2]
        while True:
            c = dict(card(int(i),'full',j,next_seed()), opening='random', profile='reach')
            if FAR.portfolio(c,0)[0]['sector'] == flank:
                break
        cards.append(dict(c,reply_seed=next_seed()))
    pair = dict(assessment=cards[:N_PAIR])
    inputs = [STOCK,*OPTIONS.values(),BASE.lesson.FEEDS,FAR.ATLAS,FAR.ROUTES,
              Path(FAR.__file__).resolve().relative_to(Path.cwd()), donor.RESULT, donor.PROOF, Path(__file__).resolve().relative_to(Path.cwd())]
    inputs += [BASE.bank(p) for p in (STOCK,*OPTIONS.values())]
    plan = dict(schema='tt282-public-local-repertoire-v1',assessment=cards,paired=pair,
                input_sha256={str(p):_hash(p) for p in inputs},exclusion_manifests=historical,
                denied_count=len(denied),pool_size=len(available),cap=CAP,seed=SEED,
                gate=dict(projected_abs_x_m=PUBLIC_X,receive_y_m=RECEIVE_Y),min_resolved_per_choice=MIN_RESOLVED,
                scope='Set aside fixed novel distinct measured releases and reply seeds without physical screening. '
                      'Nominal first-proposal wing balanced by TT263 seeding only, never revealed to the near learner. '
                      'Gate one first search from public optical projection. Randomize complete ordinary retrieval '
                      'repertoires dose12 vs retained19 within public sign, returning to the immutable TT267 lookup '
                      'after the first receive. Both alternatives share the incumbent actor, home, and all motor filters. '
                      'Update after each point from public legal scoring side and completion alone. '
                      'Keep first reward and two-return yield distinct from efficacy conditional on a legitimate far reply. '
                      'No actual far2 or unresolved episode cannot provide a delayed conditional label. '
                      'No same-release debug or donor tuning. First twelve prospective cards also get intact stock paired. ')
    for p,d in ((PLAN,plan),(PAIRED,pair)):
        if p.exists() and _read(p)!=d:
            raise ValueError('Prospective assignment was already locked')
        _write(p,d)
    print('TT282 sealed',len(available),[c['id'] for c in cards],flush=True)


def checked():
    p=_read(PLAN)
    if p['paired']!=_read(PAIRED) or any(_hash(Path(k))!=v for k,v in p['input_sha256'].items()):
        raise ValueError('Sealed arm, assignment or repertoire changed')
    return p


def classify(x):
    if x[4] >= -.9:
        return None,None
    t = np.clip((RECEIVE_Y-x[1])/x[4],0.,.3)
    look = float(x[0]+t*x[3])
    return ('left' if look<=-PUBLIC_X else 'right' if look>=PUBLIC_X else 'core'), look


class Selector:
    """Only public context, action choice and delayed scoreboard bits persist."""
    def __init__(self):
        self.stats = {s:{k:dict(n=0,first=0,second_opportunity=0,resolved=0,next=0) for k in OPTIONS} for s in SIDES}

    def choose(self, side):
        ks = tuple(OPTIONS)
        entries = self.stats[side]
        n=sum(v['n'] for v in entries.values())
        j=SIDES.index(side)
        rng=np.random.default_rng([SEED+731,n//4,j])
        order=rng.permutation([0,0,1,1])
        chosen, mode=ks[order[n%4]], 'forced_balanced'
        if all(v['resolved']>=MIN_RESOLVED for v in entries.values()):
            first={k:(v['first']+1)/(v['n']+2) for k,v in entries.items()}
            opp={k:(v['second_opportunity']+1)/(v['first']+2) for k,v in entries.items()}
            nxt={k:(v['next']+1)/(v['resolved']+2) for k,v in entries.items()}
            yield_={k:(v['next']+1)/(v['n']+2) for k,v in entries.items()}
            a,b=sorted(ks,key=lambda k:nxt[k],reverse=True)
            # Never prefer a conditional winner with fewer first or second chances,
            # or fewer actual consecutive successes per assignment.
            support=(nxt[a]-nxt[b]>=.125 and first[a]>=first[b] and opp[a]>=opp[b] and yield_[a]>=yield_[b])
            if support and np.random.default_rng([SEED+977,n,j]).random() >= .25:
                chosen,mode=a,'delayed_preference'
        return chosen,mode

    def update(self, choice, outcome):
        if not choice or choice['role'] not in OPTIONS:
            return
        st=self.stats[choice['context']][choice['role']]
        st['n']+=1
        st['first']+=int(outcome['first_own'])
        st['second_opportunity']+=int(outcome['second_far'])
        st['resolved']+=int(outcome['next_own'] is not None)
        st['next']+=int(outcome['next_own'] is True)


class Episode:
    def __init__(self, selector, stock):
        self.selector,self.stock=selector,stock
        self.choice = None
        self.legal = []
        self.natural = False
        self.lookups=[]

    def receive(self, events, done, capped):
        # The evaluator passes only side of legal payments and terminal status.
        for k in events:
            if not self.legal and k==1:
                continue  # Uncontrolled initial near launch.
            self.legal.append(k)
        self.natural |= bool(done and not capped)

    def gate(self,tick,x):
        role,look=classify(x)
        if self.choice is None and len(self.legal)<2 and role is not None:
            which,mode=(self.selector.choose(role) if role in SIDES and not self.stock else ('incumbent','default'))
            self.choice=dict(tick=tick,context=role,role=which,mode=mode,projection=look,optical=x.tolist())
        return self.choice['role'] if self.choice is not None and len(self.legal)<2 else 'incumbent'

    def outcome(self):
        law=[-1,1,-1,1]
        if self.legal!=law[:len(self.legal)]:
            raise ValueError('Invalid public score alternation')
        far1, first, far2, second=[len(self.legal)>=j for j in (1,2,3,4)]
        value=second if (second or (far2 and self.natural)) else None
        reason=('next_paid' if value is True else 'next_missed' if value is False else
                'no_first_delivery' if not far1 else 'first_not_paid' if not first else
                'missing_second_delivery' if not far2 else 'second_unresolved')
        return dict(first_far=far1,first_own=first,second_far=far2,next_own=value,reason=reason)


def play(role):
    p=checked()
    target=ROOT/(role+'.json.gz')
    selector=Selector()
    if target.exists():
        prev=_read(target)
        if prev['cards']!= (p['assessment'] if role=='mixed' else p['paired']['assessment']):
            raise ValueError('Cannot resume changed prospective cards')
        for r in prev['rows']:
            d=r['tt282']; selector.update(d['choice'],d['public_outcome'])
            if digest_json(selector.stats)!=d['updated_stats']:
                raise ValueError('Ledger did not restore')
    shelves={k:deque(load_rows(s)) for k,s in OPTIONS.items()}
    ordinary=BASE.MP.play

    def instrument(*a,**kw):
        arena,actor=a[0],a[10]
        episode=Episode(selector,role=='incumbent')
        bank=actor.priors
        search,retrieve,exchange=actor.search,bank.priors,arena.exchange
        active='incumbent'

        def observe(tick,x,q,ref,baseline):
            nonlocal active
            active=episode.gate(tick,x)
            return search(tick,x,q,ref,baseline)

        def local(x,q,ref,limit):
            available=retrieve(x,q,ref,limit)
            if active=='incumbent':
                return available
            old=bank.online
            try:
                bank.online=shelves[active]
                alternatives=retrieve(x,q,ref,limit)
            finally:
                bank.online=old
            def signed(v):
                return digest_json([(s.tolist(),bool(b)) for s,b in v])
            sa,sb=signed(available),signed(alternatives)
            episode.lookups.append(dict(role=active,incumbent=sa,proposed=sb,changed=sa!=sb))
            return alternatives

        def tick(*aa,**kk):
            r=exchange(*aa,**kk)
            _,_,done,capped,info=r
            bits=[e['side'] for e in info['events'] if e['kind']=='legal_return']
            natural=done and any(e['kind']=='point' for e in info['events'])
            episode.receive(bits,natural,capped)
            return r

        with (patch.object(actor,'search',observe),patch.object(bank,'priors',local),
              patch.object(arena,'exchange',tick)):
            r=ordinary(*a,**kw)
        out=episode.outcome()
        if (r['score']['learner'] != int(out['first_own'])+int(out['next_own'] is True)
                or r['score']['opponent']!=int(out['first_far'])+int(out['second_far'])
                or r['memory']['before']!=r['memory']['after']):
            raise ValueError('Public feedback ledger or immutable stock checkpoint differed')
        selector.update(episode.choice,out)
        r['tt282']=dict(choice=episode.choice,lookups=episode.lookups,public_outcome=out,
                        updated_stats=digest_json(selector.stats))
        print('TT282',role,a[7]['id'],episode.choice and (episode.choice['context'],episode.choice['role']),
              out['reason'],sum(x['changed'] for x in episode.lookups),flush=True)
        return r

    plan=PLAN if role=='mixed' else PAIRED
    args=Namespace(n=len(_read(plan)['assessment']),mode='frozen',deck='assessment',cap=CAP,
                   feeds=BASE.lesson.FEEDS,resume=target.exists())
    with (patch.object(BASE.validator,'opp',FAR),patch.object(GAME,'full',FAR),
          patch.object(GAME,'validate_row',BASE.validator.validate_row),patch.object(BASE.MP,'play',instrument)):
        GAME.evaluate(args,STOCK,plan,target)


def outgoing(r):
    delivered=r['placements']['delivered']
    if not delivered:
        return None
    z=native.response(r,delivered[0]); a,b=z['separated'],z['legal']
    return dict(out_xyz=a['velocity'] if a else None,far_bounce=b['location'] if b else None)


def status(r):
    x=r['tt282']['public_outcome']
    if x['reason']!='missing_second_delivery':
        return x['reason']
    win=next((e for e in reversed(r['events']) if e['kind']=='point'),None)
    first=r['placements']['delivered'][0]
    pay=native.response(r,first)['legal']
    contacts=sum(1 for e in r['events'] if e['kind']=='contact' and e.get('side')==-1 and e['time']>pay['time'])
    if win is None:
        return 'missing_second_unfinished'
    if win['winner']!=1:
        return 'missing_second_other_terminal'
    return 'far_fault_after_paddle_contact' if contacts else 'far_fault_no_paddle_contact'


def report():
    p=checked()
    a,b=(_read(ROOT/(role+'.json.gz')) for role in ('mixed','incumbent'))
    if a['cards']!=p['assessment'] or b['cards']!=p['paired']['assessment'] or len(a['rows'])!=N or len(b['rows'])!=N_PAIR:
        raise ValueError('Await actual assigned pilot and paired controls')
    sel=Selector(); counts=defaultdict(Counter); pairs=[]
    for r in a['rows']:
        d=r['tt282']; out=d['public_outcome']; c=d['choice']
        sel.update(c,out)
        key=f"{c['context']}:{c['role']}" if c else 'no_gate'
        m=counts[key]
        m['episodes']+=1
        m['first_actual']+=int(out['first_far'])
        m['first_paid']+=int(out['first_own'])
        m['far2_opportunities']+=int(out['second_far'])
        m['next_paid']+=int(out['next_own'] is True)
        m['conditional_resolved']+=int(out['next_own'] is not None)
        m['altered_lookup_episodes']+=any(l['changed'] for l in d['lookups'])
        m['delayed_preference']+=bool(c and c['mode']=='delayed_preference')
        m[status(r)]+=1
    for c,x,y in zip(p['assessment'][:N_PAIR],b['rows'],a['rows'][:N_PAIR],strict=True):
        actual=[r['placements']['delivered'] for r in (x,y)]
        same=bool(all(actual) and BASE.incoming(x)==BASE.incoming(y))
        ox,oy=map(outgoing,(x,y))
        dx=(np.asarray(oy['out_xyz'])-np.asarray(ox['out_xyz'])).tolist() if ox and oy and ox['out_xyz'] and oy['out_xyz'] else None
        px,py=[r['tt282']['public_outcome'] for r in (x,y)]
        differing=BASE.first_diff(x,y)
        pairs.append(dict(id=c['id'],same_actual_opening=same,public_choice=y['tt282']['choice'],
                          first_distinct_command_tick=differing,scores=[px,py],
                          first_outgoing=[ox,oy],outgoing_velocity_delta_xyz_mps=dx,
                          terminations=[status(x),status(y)]))
    got={s:all(v['resolved']>=MIN_RESOLVED for v in sel.stats[s].values()) for s in SIDES}
    print('TT282 counts',dict(counts),'coverage',got,flush=True)
    _write(RESULTS,dict(protocol=_hash(PLAN),policy_stats=sel.stats,pilot=dict(counts),paired=pairs,
                       resolved_coverage_by_public_context=got,
                       no_confirmation_authorized=not any(got.values())))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','mixed','incumbent','report'))
    s=parser.parse_args().stage
    if s in ('mixed','incumbent'):
        play(s)
    elif s=='seal':
        ROOT.mkdir(exist_ok=True,parents=True)
        seals()
    else:
        report()
