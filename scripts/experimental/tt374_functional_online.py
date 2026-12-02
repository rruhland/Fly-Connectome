"""One live paid bank, preserving a few recently issued and paid public query slates."""
from argparse import ArgumentParser
from collections import Counter, deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h, tt370_functional_guard as theorem, tt371_long_ordinary as shared
from .tt19_view_full_game import digest_json
from .tt39_turn_time import turn_time
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt374_functional_online')
PLAN=ROOT/'protocol.json'
G=h.GAME
MP=G.MP
SOURCE=shared.SIX
MAX_GUARDS=6
AGE_PAID=48
MIN_KEY_SEPARATION=1.10
CREDIT_WINDOW=18
EPS=theorem.EPS


def file(role):return ROOT/(role+'.json.gz')

def scope_plan(name):return shared.subplan(name)


def seal():
    p=shared.seal();decks=p['decks']; d=dict(schema='tt374-one-bank-causal-public-rehearsal-v1',
        shared_plan=str(shared.PLAN),pins={str(f):_hash(f) for f in (shared.PLAN,SOURCE,G.weights(SOURCE),
               *[scope_plan(s) for s in ('practice','fresh','reuse')],Path(__file__),Path(theorem.__file__),Path(MP.__file__))},
        caps=dict(max_guards=MAX_GUARDS,expiry_measured_paid=AGE_PAID,query_separation=MIN_KEY_SEPARATION,
                  retrospective_public_window_ticks=CREDIT_WINDOW,unchanged_capacity=768,max_replacement_groups=theorem.SEARCH_GROUP_LIMIT),
        practice_ids=[c['id'] for c in decks['practice']['assessment']],fresh_ids=[c['id'] for c in decks['fresh']['assessment']],
        reuse_ids=[c['id'] for c in decks['reuse']['assessment']],
        method='Single stock live actor and stock lookup. On genuine award, consider the last actually issued accepted '
               'lease in the public optical encounter window. Only an accepted credited-derived lease that really changed '
               'the issued reference and can be verified against the current ordered lookup can be protected. Start with '
               'zero guards, no TT320 queries, no synthetic anchors, no input labels or private state. Six diverse recent '
               'query slates, expire after 48 actual paid awards. Preserve every selected online row of these slates and '
               'reject an atomic new paid packet if any row would outrank an existing guarded slate. Otherwise replace an '
               'equal-count set of oldest unprotected whole groups. The ordinary earned capture and candidate reader '
               'remain unchanged. No new controls, probes or nominal searches at write time. All 24 actual ordinary '
               'points, independent fresh held 8 and reused previously sealed 8 are exactly shared with FIFO.',
        decision='Require measured insertions and real guarded queries, compare read-competition and eviction veto '
                 'counts, active 24 point histories and frozen separately paired full points. Judge the fresh assay first '
                 'against equal-start FIFO and both relative to after-six common entrance. Keep every fail/no feed and '
                 'separate physical same-arrival gains or losses from differing full points. No threshold retuning.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Functional rule or common assignment changed')
    if not PLAN.exists():_write(PLAN,d)
    return d,p


class GuardStore:
    def __init__(self,saved=None):
        self.reward=0 if saved is None else int(saved['reward'])
        self.anchors=[] if saved is None else saved['anchors']
        self.indices=None
        self.serialized=0.
        if saved and len(self.anchors)>MAX_GUARDS:raise ValueError('Guard capacity exceeded')

    def snapshot(self):return dict(reward=self.reward,anchors=list(self.anchors))

    @staticmethod
    def devices(memory):
        return list(memory.online)

    def lock_ids(self):return {q for a in self.anchors for q in a['locked_rows']}

    def placement(self,rows):
        if self.indices is None:
            self.indices={theorem.row_id(q):q[-1] for q in rows}
        return self.indices

    def verify(self,rows):
        ids=self.placement(rows)
        if len(rows)!=768 or not self.lock_ids()<=ids.keys():raise ValueError('Bank and functional lock receipt disagree')

    def choose_anchor(self, candidate, rows):
        self.anchors=[q for q in self.anchors if self.reward-q['born_paid']<AGE_PAID]
        if candidate is None:return 'no_verified_credited_lease'
        if any(np.linalg.norm(np.array(candidate['key'])-q['key'])<MIN_KEY_SEPARATION for q in self.anchors):
            return 'near_existing_public_key'
        if not set(candidate['locked_rows'])<=self.placement(rows).keys():return 'no_exact_online_support'
        self.anchors.append(dict(candidate,born_paid=self.reward))
        if len(self.anchors)>MAX_GUARDS:self.anchors.pop(0)
        return 'new_actual_paid_anchor'

    def admit(self, rows, packet, candidate):
        self.reward+=1
        self.verify(rows)
        d0=len(self.anchors);decision=self.choose_anchor(candidate,rows); blocked=[]; evicted=[]
        if not packet:
            return rows,dict(guard=decision,status='no_ordinary_earned_rows',blocked_ticks=[],evicted=[],anchors=len(self.anchors))
        states=np.asarray([x[0] for x in packet]);keys=np.asarray([x['key'] for x in self.anchors])
        if len(keys):
            dist=np.maximum(0.,np.linalg.norm(states[None]-keys[:,None],axis=2)-.10)
            ids=np.flatnonzero(np.min(dist,axis=1)<=np.asarray([x['cutoff'] for x in self.anchors])+EPS)
            blocked=[dict(born_paid=self.anchors[j]['born_paid'],tick=self.anchors[j]['tick']) for j in ids]
        if blocked:
            return rows,dict(guard=decision,status='protected_slate_crowding',blocked_ticks=blocked,evicted=[],anchors=len(self.anchors))
        lock={self.placement(rows)[q] for q in self.lock_ids()}; grouped=theorem.grouped(rows)
        evict=theorem.replacement(grouped,len(packet),lock)
        if not evict:
            return rows,dict(guard=decision,status='no_equal_unprotected_groups',blocked_ticks=[],evicted=[],anchors=len(self.anchors))
        keep=set(evict); out=[v for v in rows if v[-1] not in keep]+list(packet); self.indices=None
        self.verify(out)
        evicted=[list(x) for x in evict]
        return out,dict(guard=decision,status='admitted',blocked_ticks=[],evicted=evicted,anchors=len(self.anchors))


def hash_lookup(returned):return [[theorem.signature(x),bool(on)] for x,on in returned]


def classify(memory, candidate, rows):
    """Build the exact captured stock shortlist contract only at own physical pay."""
    if candidate['limit']!=7 or len(candidate['lookup'])!=7:return None
    ix=np.asarray(candidate['key']); n=len(memory.rows)
    ds,ind=memory.tree.query(ix,min(160,n))
    # Same distance bias, static then online tie ordering, and group dedup as Fragments.priors.
    z=[(float(d),False,int(j),memory.rows[j][-1]) for d,j in zip(ds,ind,strict=True)]
    z.extend((float(d),True,j,rows[j][-1]) for j,d in enumerate(theorem.rank_distance(rows,ix)))
    keep=[]; seen=set()
    for d,on,j,label in sorted(z,key=lambda q:q[0]):
        if label in seen:continue
        if len(keep)>=2 and d>3.1:break
        seen.add(label);keep.append((d,on,j))
        if len(keep)==7:break
    lookup=[[theorem.signature((rows if on else memory.rows)[j][1]),on] for d,on,j in keep]
    if len(keep)!=7 or lookup!=candidate['lookup']:
        # Never infer an exact guard when another stock version orders a tie differently.
        return None
    locked=[theorem.row_id(rows[j]) for d,on,j in keep if on]
    if not locked:return None
    return dict(key=candidate['key'],tick=candidate['tick'],cutoff=keep[-1][0],locked_rows=locked,
                ordered_goal_fingerprints=lookup,used_source=candidate['chosen'])


def treatment(orig,store):
    def play(*args,**kw):
        actor=args[10]; mem=actor.priors; stride,lower,upper=args[3:6]
        search,get,train=actor.search,mem.priors,mem.keep
        pending=deque(maxlen=24); capture=None; events=[]
        metered=Counter(); entering=digest_json(store.snapshot()); start_reward=store.reward
        store.indices=None;store.verify(list(mem.online))
        def retrieval(x,q,ref,count):
            nonlocal capture
            out=get(x,q,ref,count)
            capture=(x,q,ref,count,out)
            return out
        def search_once(t,x,q,ref,base):
            nonlocal capture
            capture=None; before=len(actor.notes)
            search(t,x,q,ref,base)
            if len(actor.notes)==before:return
            note=actor.notes[-1]; chosen=note.get('chosen')
            if not chosen or actor.tick!=t or actor.best is None:return
            a=process_time()
            wanted=np.clip(np.asarray(actor.best[0]),lower,upper)
            issued=np.clip(ref+np.clip((wanted-ref)/stride,-.8,.8)*stride,lower,upper)
            q=dict(tick=t,chosen=chosen,applied_reference=issued.tolist(),physical_change=bool(np.any(issued!=ref)))
            if chosen.startswith('credited') and capture is not None and q['physical_change']:
                x0,q0,ref0,limit,goals=capture
                q.update(key=MP.query(x0,q0,ref0).tolist(),limit=limit,lookup=hash_lookup(goals))
            pending.append(q);metered['observer_cpu_s']+=process_time()-a
        def write(archive,tag):
            a=process_time(); rows=list(mem.online); shadow=deque()
            with patch.object(mem,'online',shadow):generated=train(archive,tag)
            if generated!=len(shadow) or any(r[-1]!=tag for r in shadow):raise ValueError('Ordinary true paid candidate capture changed')
            t=turn_time([(k,x) for k,x,*_ in archive]) if generated else None
            one=None; source=None; verify_status='missing_optical_phase'
            if t is not None:
                real_reference={k:r for k,x,q,prev,r in archive}
                candidates=[r for r in pending if 0<t-r['tick']<=CREDIT_WINDOW and r['tick'] in real_reference
                           and r['physical_change'] and np.array_equal(real_reference[r['tick']],r['applied_reference'])]
                if candidates:
                    source=candidates[-1]['chosen']
                    if 'lookup' in candidates[-1]:
                        one=classify(mem,candidates[-1],rows);verify_status='exact_lookup' if one else 'rank_contract_unsupported'
                    else:verify_status='latest_used_lease_not_credited'
                else:verify_status='no_recent_applied_lease'
            out,record=store.admit(rows,tuple(shadow),one); kept=len(shadow) if record['status']=='admitted' else 0
            if kept:
                mem.online.clear();mem.online.extend(out)
                if hasattr(mem,'stamp'):mem.stamp=None
            events.append(dict(tag=list(tag),optical_turn_tick=t,actual_credited_source=source,
                               verify_status=verify_status,ordinary_would_write=len(shadow),written=kept,
                               new_guard=one if record['guard']=='new_actual_paid_anchor' else None,**record))
            pending.clear();metered['write_cpu_s']+=process_time()-a
            return kept
        with (patch.object(mem,'priors',retrieval),patch.object(actor,'search',search_once),
              patch.object(mem,'keep',write)):
            row=orig(*args,**kw)
        if len(events)!=row['score']['learner'] or store.reward-start_reward!=len(events):
            raise ValueError('Usage/admission was not gated by an actual previously unseen own award')
        if row['planner'].get('credited_fragments',0)!=sum(q['written'] for q in events):
            raise ValueError('Guarded writes do not describe actual retained paid fragments')
        row['tt374']=dict(state_digest_before=entering,guards_after=store.snapshot(),receipts=events,
                          metered_cpu_s=dict(metered),chronological_own_rewards=store.reward)
        return row
    return play


def valid(path,n):
    p,shared0=seal(); d=shared.validate_training(path,n)
    initial=digest_json(GuardStore().snapshot()); age=0
    for r in d['rows']:
        q=r['tt374']; rec=q['receipts']; age+=len(rec)
        if (q['state_digest_before']!=initial or q['chronological_own_rewards']!=age or q['guards_after']['reward']!=age
            or len(rec)!=r['score']['learner'] or len(q['guards_after']['anchors'])>MAX_GUARDS
            or any(not a['tag'][0]=='live' for a in rec) or r['planner'].get('credited_fragments',0)!=sum(a['written'] for a in rec)):
            raise ValueError('True applied-credit guard chronology or state changed')
        initial=digest_json(q['guards_after'])
    with np.load(G.weights(path)) as f:
        end=GuardStore(d['rows'][-1]['tt374']['guards_after']);end.verify(load_rows(path))
    return d


def run(role):
    s,p=seal(); table={'practice':('practice',SOURCE,True),
                       'fresh':('fresh',file('practice'),False),'reuse':('reuse',file('practice'),False)}
    scope,source,live=table[role];dest=file(role); deck=p['decks'][scope]
    if not live:valid(source,shared.DOSE)
    model=None;saved=None
    if live and dest.exists():
        d=_read(dest);n=len(d['rows']);valid(dest,n);saved=d['rows'][-1]['tt374']['guards_after']
        midway=ROOT/'practice-12.json.gz'
        if n==12 and not midway.exists():
            G.weights(midway).write_bytes(G.weights(dest).read_bytes());midway.write_bytes(dest.read_bytes())
    store=GuardStore(saved); model=treatment(G.MP.play,store) if live else G.MP.play
    def shots(f):
        if Path(f)!=G.FEEDS:raise ValueError('Different historical measured shot input')
        return {int(i):v for i,v in deck['shots'].items()}
    with (patch.object(G,'checked',lambda:deck),patch.object(G,'FORKS',()),patch.object(G,'CAP',deck['cap']),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.MP,'play',model),
          patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt374-'+role,plan=scope_plan(scope),path=dest,source=source,draw_count=len(deck['assessment']),live=live)
    if live:
        d=valid(dest,shared.DOSE);valid(ROOT/'practice-12.json.gz',12)
    else:d=verify_frozen(role)
    return d


def verify_frozen(role):
    _,p=seal(); deck=p['decks'][role]; f=file(role); source=file('practice'); result=h.finished(f,len(deck['assessment']))
    with np.load(G.weights(f)) as a,np.load(G.weights(source)) as b:
        if any(not np.array_equal(a[k],b[k]) for k in ('states','goals','tags')):raise ValueError('Frozen bank updated')
    if (result['cards']!=deck['assessment'] or result['carry_sha256']!=_hash(source) or
            result['plan_sha256']!=_hash(scope_plan(role)) or result['cap']!=deck['cap'] or result['mode']!='frozen' or
            any(q['portfolio']!=h.portfolio('ordinary',c,q['leg']) for c,z in zip(result['cards'],result['rows'],strict=True)
                for q in z['placements']['requested'])):
        raise ValueError('Not the settled same fresh real point')
    return result


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','practice','fresh','reuse'));o=a.parse_args().stage
    seal() if o=='seal' else run(o)
