"""Compare ordinary FIFO with genuinely online TT239 retention from the same TT287 entrance."""
from argparse import ArgumentParser, Namespace
from collections import deque
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np

from . import tt294_earned_retention as previous, tt296_roster as roster
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows, identical
from .tt39_carry_joints import Carried


t=previous.tt287
ROOT=roster.ROOT
PLAN,LIVE,BR,FIFO=(ROOT/k for k in ('protocol.json','online-coverage.json.gz','training-boundary.json','fifo-prefix.json'))
SOURCE=t.LIVE
N_TRAIN=8
CASES=previous.CASES
DIAG=ROOT/'probe-plan.json'
BANK=previous.BANK
FILES={'fifo':FIFO,'coverage':LIVE,'entry':SOURCE}
CALLBACK={**{k:getattr(t,k) for k in ('checked','resolved','evaluate','same_offers')},
          'mpc':t.MP.play,'credit':Carried.keep}


def signature(f):
    return sha256(getsource(f).encode()).hexdigest()


class Controller:
    """Only consumes the normal optical capture generated at a paid return."""
    def __init__(self, rows):
        if len(rows)!=768:
            raise ValueError('Ordinary arm and coreset must have the same full slots')
        self.rows=dict(enumerate(rows))
        self.core=previous.earlier.CoverageBank(rows)
        self.next=len(rows)

    def offer(self,v):
        i=self.next
        self.next+=1
        dropped=self.core.offer(v,i)
        if dropped is not None:
            self.rows[i]=v
            del self.rows[dropped]
        return i,dropped

    def logical_bank(self):
        return deque([self.rows[i] for i in self.core.indices()],maxlen=768)

    def protocol_state(self):
        # Slots and global monotonically increasing indexes preserve the
        # exact np.argmin ordering at the next candidate, even for ties.
        return dict(slots=self.core.at.tolist(),next=self.next)

    def digest(self):
        return previous.lineage.frozen(self.logical_bank(),0).priors.digest()


def decode(packet):
    return (np.asarray(packet['context']),np.asarray(packet['goals']),tuple(packet['tag']))


def after_point(row, r, serial, expected):
    if row['memory']['before']!=expected:
        raise ValueError('Physical retained rows changed before this point')
    saved=row['tt296']; events=saved['credits']
    if [w['tag'] for w in events] != [['live',serial,n] for n in range(1,row['score']['learner']+1)]:
        raise ValueError('Recorded admission missing actual stock legal reward or used an unearned one')
    n=0
    for w in events:
        for g in w['actual_candidates']:
            move=decode(g)
            if list(move[-1])!=w['tag'] or previous.earlier.signature(move)!=g['movement_sha256']:
                raise ValueError('Capture bytes not from this actual paid physical event')
            i,j=r.offer(move)
            if [i,j]!=[g['index'],g['dropped']]:
                raise ValueError('Actual live decision followed a different coverage or timing rule')
            n+=int(j is not None)
    if (n!=row['planner'].get('credited_fragments',0) or saved['slot_state_after']!=r.protocol_state()
            or r.digest()!=row['memory']['after']):
        raise ValueError('Reconstructed live retention disagrees with archived returned bank')
    return row['memory']['after']


def build_control():
    """Archive exactly the known FIFO state without running a second actor."""
    s=previous.checked()
    source=_read(previous.FIFO); train=source['rows'][:N_TRAIN]
    parent=load_rows(SOURCE); b=deque(parent,maxlen=768)
    rows,ages,_=previous.earlier.read_motion(previous.STREAM)
    initial_serial=previous.stamp(SOURCE)
    counts=[]
    for j,r in enumerate(train,1):
        if previous.lineage.frozen(b,initial_serial+j-1).priors.digest()!=r['memory']['before']:
            raise ValueError('Archive prefix did not start at shared actual TT287 checkpoint')
        v=[rows[i] for i in np.flatnonzero(ages==8+j)]
        n=r['planner'].get('credited_fragments',0)
        if len(v)!=n or any(w[2][:2]!=('live',initial_serial+j) for w in v):
            raise ValueError('Not the exact ordinary earned FIFO point')
        b.extend(v); counts.append(n)
        if previous.lineage.frozen(b,initial_serial+j).priors.digest()!=r['memory']['after']:
            raise ValueError('Derived prefix did not reach the actual native stored digest')
    model=previous.lineage.frozen(list(b),initial_serial+len(train))
    digest=t.COURSE.save(model,BANK(FIFO))
    d=dict(cards=source['cards'][:N_TRAIN],rows=[dict(memory=r['memory']) for r in train],
           ttl=previous._hash(previous.FIFO),checkpoint_sha256=digest,serial=model.serial,credited=counts,
           gained=sum(counts),scope='Exact factual TT291 first eight archived live games; actual written rows verified.')
    if FIFO.exists() and _read(FIFO)!=d:
        raise ValueError('Exact factual comparison prefix changed')
    _write(FIFO,d)
    return d


def seal():
    if PLAN.exists():
        return checked()
    p=roster.seal(); control=build_control(); training=control['cards']
    if training!=previous.tt291.checked()['practice'][:N_TRAIN] or len(training)!=N_TRAIN:
        raise ValueError('Comparison is not the first eight canonical training games')
    roles=['fifo','coverage','entry']
    _write(DIAG,dict(assessment=_read(previous.DIAG)['assessment'],cap=4,
                    scope='Fixed known core loss and earlier outer gain. Not fresh. Archived entry reused.'))
    inputs=(roster.ALLOCATION,Path(roster.__file__),Path(__file__),DIAG,t.PLAN,previous.tt291.PLAN,
            SOURCE,BANK(SOURCE),FIFO,BANK(FIFO),previous.PLAN,previous.HISTORY,previous.STREAM,
            previous.FIFO,BANK(previous.FIFO),Path(previous.earlier.__file__),t.FEEDS,t.MP.BANK,t.COURSE.OPTIC,
            t.opponent.ATLAS,t.opponent.ROUTES,*t.opponent.OFFER_SOURCES,Path(t.opponent.__file__),Path(t.active.__file__))
    q=dict(schema='tt296-real-online-coverage-vs-matched-fifo-prefix-v1',assessment=p['assessment'],practice=training,
           starts=N_TRAIN,cap=t.CAP,entry_serial=previous.stamp(SOURCE),
           entrance=_read(SOURCE)['rows'][-1]['memory']['after'],analysis_roles=roles,nominal_fresh_n=len(p['assessment']),
           inputs={str(f):_hash(f) for f in inputs},callbacks={k:signature(v) for k,v in CALLBACK.items()},
           practice_rule='From the exact attained TT287 endpoint, play all first eight immutable TT291 measured '
                         'training releases and draw streams as independent real whole points. Same standard full TT273 '
                         'physical opponent, stock body, public cameras/encoders and paid capture. The coreset branch '
                         'alone replays these starts live with its own rewards; the unchanged FIFO branch uses the '
                         'identical earlier completed factual trajectory. No matching actual exposure by truncating '
                         'a point, conditioning an opponent, or repeating a loss. Never read a held score to choose '
                         'training duration or selection. Every fresh actual failure remains part of the assessment.',
           major='Compare the actual frozen online coverage and factual FIFO endpoints on all eight prospectively '
                 'unseen frozen TT273 starts. The unchanged TT287 entrance goes on the same roster as a causal anchor. '
                 'Only one frozen exercise per role per start. Two short 11352/10756 archived probes are separately '
                 'diagnostic. Online selection receives only stock paid camera/encoder/command captures. '
                 'Earlier retained movements are not supplied as new rewards. Full whole-point score comparisons, '
                 'actual identical paired ball outcomes, exposure disparity and timing each have their own denominator.')
    _write(PLAN,q)
    return q


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['inputs'].items()) or any(signature(CALLBACK[k])!=v for k,v in p['callbacks'].items()):
        raise ValueError('Sealed actual memory, opponent, capture or scope changed')
    return p


def train():
    p=checked(); real=t.MP.play
    ctrl=Controller(load_rows(SOURCE)); cursor=0; actual=_read(LIVE)['rows'] if LIVE.exists() else []
    final=p['entrance']
    for cursor,row in enumerate(actual,1):
        final=after_point(row,ctrl,p['entry_serial']+cursor,final)
    if actual and not all(identical(a,b) for a,b in zip(ctrl.logical_bank(),load_rows(LIVE),strict=True)):
        raise ValueError('Exact restored slot state does not match actual saved point-boundary checkpoint')

    def instrument(*args,**kwargs):
        nonlocal cursor,final
        model=args[10]; c=args[7]
        if (c!=p['practice'][cursor] or model.serial!=p['entry_serial']+cursor
                or model.priors.digest()!=final):
            raise ValueError('Live actor missed exact same ordered physical start')
        stock_keep=model.priors.keep; credits=[]; cpu_capture=0.;cpu_filter=0.;stamp=monotonic()

        def only_after_paid(archive,tag):
            nonlocal cpu_capture,cpu_filter
            online=model.priors.online
            captured=deque()
            started=process_time()
            try:
                model.priors.online=captured
                n=stock_keep(archive,tag)
            finally:
                model.priors.online=online
            cpu_capture+=process_time()-started
            if n!=len(captured) or any(r[2]!=tag for r in captured):
                raise ValueError('The ordinary legal-return capture changed')
            started=process_time(); log=[]; kept=0
            for x in captured:
                i,drop=ctrl.offer(x)
                if drop is not None:
                    kept+=1
                log.append(dict(index=i,dropped=drop,context=x[0].tolist(),goals=x[1].tolist(),
                                tag=list(x[2]),movement_sha256=previous.earlier.signature(x)))
            if kept:
                model.priors.online=ctrl.logical_bank()
            cpu_filter+=process_time()-started
            credits.append(dict(tag=list(tag),actual_candidates=log))
            return kept

        observer=t.active.Trace(args[0])
        with patch.object(model.priors,'keep',only_after_paid),patch.object(args[0],'_contacts',observer.capture):
            row=real(*args,**kwargs)
        native=observer.result(row['placements'],row['events']); ledger=t.resolved(row)
        if (len(native)!=ledger['legal_offers'] or row['memory']['before']!=final
                or row['memory']['after']!=ctrl.digest()
                or [w['tag'] for w in credits] != [['live',model.serial,k] for k in range(1,ledger['paid']+1)]):
            raise ValueError('Ordinary native cue or output changed')
        if not cursor:
            first=_read(previous.FIFO)['rows'][0]
            # Same state/runtime before learning: the first command divergence
            # must occur only after a real common legal payout.
            t.matched_fork(0,first,row)
        row['tt278']=native
        row['tt296']=dict(ledger,ordinal=cursor+1,credits=credits,slot_state_after=ctrl.protocol_state(),
                          normal_capture_cpu_s=cpu_capture,extra_retention_cpu_s=cpu_filter,wall_s=monotonic()-stamp)
        cursor+=1; final=row['memory']['after']
        print('TT296 live',cursor,c['id'],ledger['paid'],ledger['legal_offers'],
              sum(len(x['actual_candidates']) for x in credits),row['planner'].get('credited_fragments',0),flush=True)
        return row

    if cursor<N_TRAIN:
        args=Namespace(n=N_TRAIN,mode='live',deck='practice',cap=p['cap'],feeds=t.FEEDS,resume=LIVE.exists())
        with (patch.object(t.GAME,'full',t.opponent),patch.object(t.MP,'play',instrument),
              patch.object(t.COURSE,'_checkpoint_writer',lambda _:t.CourseGzip())):
            t.GAME.evaluate(args,SOURCE,PLAN,LIVE,'full',t.ContinuePlayer)
    finish()


def finish():
    p=checked(); d=_read(LIVE); c=Controller(load_rows(SOURCE)); state=p['entrance']
    if d['cards']!=p['practice'] or len(d['rows'])!=N_TRAIN or d['carry_sha256']!=_hash(SOURCE) or d['plan_sha256']!=_hash(PLAN):
        raise ValueError('Practice does not yet match the complete fixed physical game count')
    for j,r in enumerate(d['rows'],1):
        state=after_point(r,c,p['entry_serial']+j,state)
    s=p['entry_serial']+N_TRAIN
    if (previous.stamp(LIVE)!=s or not all(identical(a,b) for a,b in zip(c.logical_bank(),load_rows(LIVE),strict=True))):
        raise ValueError('Actually achieved frozen checkpoint differs from entire actual credit ledger')
    y=dict(plan=_hash(PLAN),tape=_hash(LIVE),bank_sha256=_hash(BANK(LIVE)),actual_starts=N_TRAIN,
           state=state,serial=s,offer_count=c.next-768,retained_online=sum(i>=768 for i in c.core.at),slot_state=c.protocol_state())
    if BR.exists() and _read(BR)!=y:
        raise ValueError('Actual frozen boundary already fixed')
    _write(BR,y)
    print('TT296 attained exit', {k:y[k] for k in ('actual_starts','offer_count','retained_online','state')},flush=True)


def exam(role,probe):
    p=checked(); source=FILES[role]
    if role=='coverage':
        if not BR.exists() or _read(BR)['tape']!=_hash(LIVE) or _read(BR)['bank_sha256']!=_hash(BANK(LIVE)):
            raise ValueError('Coverage endpoint needs physically attained full boundary')
    plan=DIAG if probe else PLAN; n=len(_read(plan)['assessment'])
    out=ROOT/(('probe-' if probe else 'held-')+role+'.json.gz')
    if probe:
        if role=='entry':
            raise ValueError('Known TT287 entry already exists on both original cases')
        with patch.object(t,'CAP',4):
            t.evaluate(role='online_retention_probe_'+role,plan=plan,path=out,source=source,draw_count=n)
    else:
        t.evaluate(role='online_retention_held_'+role,plan=plan,path=out,source=source,draw_count=n)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','train','held','probe'))
    a.add_argument('role',choices=FILES,default='coverage',nargs='?');p=a.parse_args()
    if p.stage=='seal': seal()
    elif p.stage=='train': train()
    else: exam(p.role,p.stage=='probe')
