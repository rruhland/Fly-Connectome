"""Try earned motor priors only if the intact search finds no nominal legal stroke."""
from argparse import ArgumentParser, Namespace
from collections import deque
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt278_fresh_cell_transfer as fresh, tt282_delayed_wing_choices as first
from . import tt284_transaction as transaction, tt273_cell_opponent as wide
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows


ROOT=Path('artifacts/tt284_protected_backup')
PLAN=ROOT/'protocol.json'
BASE,GAME,STOCK=first.BASE,first.GAME,first.STOCK
WING=first.OPTIONS['dose12']
N,CAP,SEED=12,240,284021226
MAX_ATTEMPTS,MAX_CANDIDATES,CPU_PER_TRY,CPU_PER_POINT=4,128,.48,1.30
PREDICT_MIN_Y=-1.12
KNOWN=(4227,7113)
PRESERVE=(10003,4977)
MODES=('stock','before','after')


def seal():
    if PLAN.exists():
        return checked()
    ROOT.mkdir(exist_ok=True,parents=True)
    histories=list(fresh.historical_paths())
    for p in sorted(Path('artifacts').glob('tt2*')):
        prefix=p.name.split('_',1)[0][2:]
        if prefix.isdecimal() and 278<=int(prefix)<=283 and p.is_dir():
            histories.extend(f for f in p.glob('*.json') if 'plan' in f.stem or 'protocol' in f.stem)
    old=_read(first.PLAN); wide_before=_read(fresh.ROOT/'before.json.gz')
    histories={str(p):_hash(p) for p in sorted(set(histories))}
    shots=measured_launches(first.BASE.lesson.FEEDS)
    denied=set(_read(fresh.PLAN)['excluded_recorded_release_ids'])|set(_read(wide.ATLAS)['source_releases'])
    seeds=set()
    for p in histories:
        for r in fresh.records(_read(Path(p))):
            i=r.get('id',r.get('release'))
            if i in shots:
                denied.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))

    def vec(i):
        return tuple(v for k,v in sorted(shots[i].items()) if k!='id')

    taken={vec(i) for i in denied if i in shots}
    available=[]
    for i,r in sorted(shots.items()):
        q=np.asarray([r[k] for k in fresh.KEYS])
        if (i in denied or vec(i) in taken or not np.all(
                (q>fresh.BASE_LOW-fresh.MARGIN)&(q<fresh.BASE_HIGH+fresh.MARGIN))):
            continue
        taken.add(vec(i)); available.append(i)
    rng=np.random.default_rng(SEED)

    def new_seed():
        while (i:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(i)
        return i

    assess=[dict(card(int(i),'full',j,new_seed()),opening='random',profile='reach',reply_seed=new_seed())
            for j,i in enumerate(rng.choice(available,N,replace=False))]
    diagnostic=[[c for c in source if c['id'] in selected]
                for source,selected in ((old['assessment'],KNOWN),(wide_before['cards'],PRESERVE))]
    if [len(k) for k in diagnostic]!=[2,2]:
        raise ValueError('Missing source and preservation controls')
    files=(STOCK,WING,BASE.bank(STOCK),BASE.bank(WING),first.PLAN,first.RESULTS,
           first.ROOT/'mixed.json.gz',first.ROOT/'incumbent.json.gz',fresh.PLAN,fresh.ROOT/'before.json.gz',
           BASE.lesson.FEEDS,wide.ATLAS,wide.ROUTES,*wide.OFFER_SOURCES,
           Path(transaction.__file__).resolve().relative_to(Path.cwd()),Path(wide.__file__).resolve().relative_to(Path.cwd()),
           Path(__file__).resolve().relative_to(Path.cwd()))
    p=dict(schema='tt284-protected-legal-backup-v1',assessment=assess,diagnostic=dict(
               source=dict(assessment=diagnostic[0],cap=first.CAP,law='tt263'),
               protection=dict(assessment=diagnostic[1],cap=CAP,law='tt273')),
           excluded_histories=histories,distinct_eligible=len(available),inputs={str(q):_hash(q) for q in files},
           held_cap=CAP,seed=SEED,meter=dict(trials_per_receive=1,attempt_limit=MAX_ATTEMPTS,max_candidates=MAX_CANDIDATES,
                                          cpu_per_try=CPU_PER_TRY,cpu_per_point=CPU_PER_POINT),
           scope='A separate nominal sandbox sees only the same optical/encoder planner state, current command reference, '
                 'and optionally the actual earlier-earned TT275 +12 bank. Only on nominal zero-legal search without '
                 'an earlier stock-accepted plan on the current receive, in a public early wing projection; one try '
                 'per paid receive. Keep the impending stock action and full state unless the backup actually selects '
                 'a stock-accepted legal plan on the same tick. A chosen alternate repertoire remains active only '
                 'until that receive pays; all subsequent chances get the old incumbent unless separately triggered. '
                 'Before-placebo uses exact old bank behind the identical two-pass search. Natural full TT273 points '
                 'with new recordings/seeds, no physics/score screening, no assigned first stratum, all blanks count. '
                 'Two archived initially-zero later-paying wing examples guard harm; archive not population evidence. '
                 'No learning during confirmation. Compare archived actual earned bank before/after behind identical controller.')
    _write(PLAN,p)
    for name,spec in p['diagnostic'].items():
        _write(ROOT/(name+'-plan.json'),dict(assessment=spec['assessment']))
    print('TT284 held',len(available),[c['id'] for c in assess],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['inputs'].items()):
        raise ValueError('Sealed program, world, or achieved bank changed')
    return p


class Sweep:
    def __init__(self,actor,alternate):
        self.actor=actor; self.alternate=alternate
        self.primary=actor.search
        self.fork=None
        self.epoch=0; self.tried=False; self.committed=False; self.saw_legal=False
        self.records=[]; self.cpu=0.; self.wall=0.
        self.eligible=0; self.searches=0

    def paid(self,legal):
        if legal:
            self.epoch+=1; self.tried=False; self.committed=False; self.saw_legal=False

    def search(self,tick,x,q,ref,base):
        player=self.actor
        self.searches+=1
        args=tick,x,q,ref,base
        if self.committed:
            original=player.priors.online
            try:
                player.priors.online=self.alternate
                return self.primary(*args)
            finally:
                player.priors.online=original
        side,projected=first.classify(x)
        possible=(side in first.SIDES and x[1]>PREDICT_MIN_Y and not self.tried and not self.saw_legal
                  and len(self.records)<MAX_ATTEMPTS and self.cpu<CPU_PER_POINT)
        if possible:
            self.eligible+=1
            t_cpu,t_wall=process_time(),perf_counter()
            if self.fork is None:
                self.fork=transaction.Fork(player,self.alternate)
            self.fork.sync_from(player)
            prep_cpu, prep_wall=process_time()-t_cpu,perf_counter()-t_wall
        n=len(player.notes)
        self.primary(*args)
        usual=player.notes[-1] if len(player.notes)>n and player.notes[-1]['tick']==tick else {}
        self.saw_legal |= bool(usual.get('legal_trials',0))
        if not possible or usual.get('legal_trials')!=0:
            if possible:
                self.cpu+=prep_cpu; self.wall+=prep_wall
            return
        self.tried=True
        t_wall=perf_counter()
        stopped,count,elapsed=self.fork.search(*args,cpu_limit=min(CPU_PER_TRY,CPU_PER_POINT-self.cpu-prep_cpu),
                                               candidates=MAX_CANDIDATES)
        self.cpu+=prep_cpu+elapsed; self.wall+=prep_wall+perf_counter()-t_wall
        fork=self.fork.other
        alt=fork.notes[-1] if len(fork.notes)>n and fork.notes[-1]['tick']==tick else {}
        got=bool(not stopped and alt.get('legal_trials') and alt.get('chosen') and np.isfinite(alt['score'])
                 and fork.best is not None and fork.tick==tick)
        self.records.append(dict(tick=tick,epoch=self.epoch,public_optical=x.tolist(),public_encoders=q.tolist(),
                                 public_reference=ref.tolist(),projection=projected,side=side,
                                 stock=usual,backup=alt,accepted=got,stopped=stopped,
                                 extra_candidates=count,cpu_s=prep_cpu+elapsed))
        if self.alternate is player.priors.online and got:
            raise ValueError('Pre-practice placebo chose a nonidentical branch')
        if got:
            self.committed=True
            self.fork.adopt(player)

    def close(self):
        if self.fork is not None:
            self.fork.close()


def rollout(role,deck):
    p=checked(); plan=PLAN if deck=='held' else ROOT/(deck+'-plan.json')
    cards=_read(plan)['assessment']
    law=first.FAR if deck=='source' else wide
    cap=CAP if deck=='held' else p['diagnostic'][deck]['cap']
    out=ROOT/f'{deck}-{role}.json.gz'
    if out.exists() and len(_read(out)['rows'])==len(cards):
        return
    dose=deque(load_rows(WING)) if role=='after' else None
    engine=BASE.MP.play

    def instrument(*a,**kw):
        env,c,m=a[0],a[7],a[10]
        if role=='stock':
            row=engine(*a,**kw)
        else:
            alternate=dose if role=='after' else m.priors.online
            route=Sweep(m,alternate)
            exchange=env.exchange

            def listen(*args,**kwargs):
                reply=exchange(*args,**kwargs)
                route.paid(any(e['kind']=='legal_return' and e.get('side')==1 for e in reply[4]['events']))
                return reply

            try:
                with patch.object(m,'search',route.search),patch.object(env,'exchange',listen):
                    row=engine(*a,**kw)
            finally:
                route.close()
            row['tt284']=dict(tries=route.records,searches=route.searches,eligible_snapshots=route.eligible,
                              backup_cpu_s=route.cpu,backup_wall_s=route.wall)
            if row['memory']['before']!=row['memory']['after']:
                raise ValueError('Backup altered incumbent memory')
        if deck!='held' and role!='after':
            previous=first.ROOT/'incumbent.json.gz' if deck=='source' else fresh.ROOT/'before.json.gz'
            archived=_read(previous)
            target=next(r for k,r in zip(archived['cards'],archived['rows']) if k==c)
            if not BASE.exact_controls(row,target):
                raise ValueError(f'Rejected alternate perturbed the ordinary policy on {c["id"]}')
        print('TT284',deck,role,c['id'],row['score']['learner'],row['score']['opponent'],
              [(x['tick'],x['accepted']) for x in row.get('tt284',{}).get('tries',[])],flush=True)
        return row

    args=Namespace(n=len(cards),mode='frozen',deck='assessment',cap=cap,feeds=first.BASE.lesson.FEEDS,resume=out.exists())
    with (patch.object(GAME,'full',law),patch.object(BASE.MP,'play',instrument)):
        GAME.evaluate(args,STOCK,plan,out)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','source','protection','held'))
    parser.add_argument('role',choices=MODES,nargs='?',default='stock')
    a=parser.parse_args()
    if a.stage=='seal':
        seal()
    else:
        rollout(a.role,a.stage)
