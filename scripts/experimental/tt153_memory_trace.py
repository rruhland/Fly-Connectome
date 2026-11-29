"""Read ordinary candidate lineage while reissuing only the verified common prefix."""

import argparse
from collections import deque
from inspect import getsourcelines
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt153_memory_factorial as study
from .tt45_rollout_reuse import STOCK_MPC

SOURCE = study.ROOT / 'first-change.json'
mpc, course = study.mpc, study.course
WINDOWS=(826,831,836,841,846)


class PrefixObserved(Exception):
    pass


class Lineage:
    def __init__(self,actor,checkpoint,post_serial):
        self.actor=actor; self.markers={}; self.labels={}; self.lookup=[]; self.ancestry={}; self.trace=[]
        source, start=getsourcelines(STOCK_MPC.search)
        patterns={
            'goals = [np.broadcast_to':'field', 'goals.append(tail(self.best':'warm',
            'goals.append(seq)':'retrieval', 'goals.append(raw_prior if':'pupil',
            'goals.extend([seeds[i]':'transport', 'goals.append(structured(sample':'sample',
            'goals.extend(extra)':'refinement',
        }
        for pattern,key in patterns.items():
            found=[i for i,s in enumerate(source,start) if s.strip().startswith(pattern)]
            if len(found)!=1:
                raise ValueError('The read-only search lineage requires the reviewed controller text')
            self.markers[found[0]]=key
        for i,(state,g,tag) in enumerate(actor.priors.online):
            new=isinstance(tag,tuple) and tag[:2]==('live',post_serial)
            old_removed=checkpoint in ('before','add-only') and i<29
            self.labels.setdefault(study.signature(g),[]).append(dict(slot=i,tag=repr(tag),
                  population='paid-3786' if new else 'displaced-old' if old_removed else 'shared-old', state=state.copy()))
        self.proposal=actor.priors.priors

    def retrieval(self,x,q,ref,limit):
        selected=self.proposal(x,q,ref,limit)
        key=mpc.query(x,q,ref)
        self.lookup=[]
        for g,online in selected:
            addr=study.signature(g)
            matches=self.labels.get(addr,[]) if online else []
            ids=[{k:v for k,v in r.items() if k!='state'} | dict(distance=float(np.linalg.norm(r['state']-key))) for r in matches]
            self.lookup.append(dict(sha256=addr,online=bool(online),matches=sorted(ids,key=lambda d:d['distance'])))
        return selected

    def on_event(self,frame,event,arg):
        env=frame.f_locals
        if event=='line':
            where=self.markers.get(frame.f_lineno)
            # Line event occurs before this one append or extend. Nothing in
            # the stock locals is written back by this ancestry observer.
            if where=='field':
                self.ancestry[0]=dict(kind='field')
            elif where:
                k=len(env['goals']); entry=dict(kind=where)
                if where=='retrieval':
                    entry['prior']=self.lookup[self.index]
                    self.index+=1
                elif where=='warm':
                    entry['previous_choice_tick']=int(self.actor.tick)
                elif where=='transport':
                    entry['parent']=int(env['i']); self.ancestry[k+1]=dict(entry)
                elif where=='sample':
                    n=len(env['seeds']); t=int(env['tick']); i=int(env['i'])
                    donor=n+((k+t)%(k-n)) if k%3==1 and k>n else i
                    if not np.array_equal(env['anchor'],env['goals'][donor]):
                        raise ValueError('Did not reconstruct this distinct candidate’s real parent')
                    entry.update(parent=donor, nominal_source=i)
                elif where=='refinement':
                    for r, donor in enumerate(np.repeat(env['elite'],3)):
                        self.ancestry[k+r]=dict(kind='refinement',parent=int(donor))
                    return self.on_event
                self.ancestry[k]=entry
        elif event=='return':
            all_goals=env.get('goals',[])
            selected=None if 'choice' not in env else int(env['choice'])
            if selected is not None and not 0<=selected<len(all_goals):
                raise ValueError('Selected trajectory was not in the actual candidate list')
            if len(self.ancestry)!=len(all_goals):
                raise ValueError('Source audit did not assign an origin to every compiled ordinary trajectory')
            self.trace.append(dict(tick=int(env['tick']), selected=selected,
                 chosen_source=None if selected is None else env['source'][selected],
                 lookup=self.lookup, candidates=[dict(sha256=study.signature(g),**self.ancestry[k]) for k,g in enumerate(all_goals)]))
        return self.on_event

    def outer(self,frame,event,arg):
        if frame.f_code is STOCK_MPC.search.__code__ and event=='call':
            self.ancestry={}; self.lookup=[]; self.index=0
            return self.on_event
        return None


def read_one(mode, feeds, plan, card, row):
    if mode=='before': bank=study.PRE
    elif mode=='after': bank=study.POST
    else: bank=study.ROOT/f'{mode}-bank.json'
    base=mpc.play; original_restore=course.resume; completed={}
    start=process_time()
    args=SimpleNamespace(mode='frozen',deck='practice',n=1,feeds=feeds,cap=240,resume=False)

    def wrapper(*pos,**kw):
        arena,actor=pos[0],pos[10]
        a=Lineage(actor,mode,plan['comparison_serial']); saved=arena.exchange; ordinary=actor.search
        n=0
        watch=set(WINDOWS)
        def command(u,f):
            nonlocal n
            want=np.asarray(row['actions'][n]); live=np.asarray(u)
            if not np.array_equal(want.view(np.uint64),live.view(np.uint64)):
                raise ValueError(f'{mode} changed an archived native control at tick {n}')
            reply=saved(u,f); n+=1
            if n==max(watch)+1:
                with_events=[e for e in row['events'] if e['time']<=arena.data.time+1e-8]
                if study.prior.integrity.digest_json(with_events)!=study.prior.integrity.digest_json(arena.events):
                    raise ValueError('Command-identical diagnostic changed the actual physical prefix')
                completed.update(controls=n, windows=a.trace, scope='Native prefix, not a full scored trial.')
                raise PrefixObserved
            return reply
        def search(t,*v):
            if t not in watch:
                return ordinary(t,*v)
            tracer=sys.gettrace()
            try:
                sys.settrace(a.outer)
                return ordinary(t,*v)
            finally:
                sys.settrace(tracer)
        with patch.object(arena,'exchange',command),patch.object(actor,'search',search),patch.object(actor.priors,'priors',a.retrieval):
            return base(*pos,**kw)
    def resize(model,f,doc):
        if f==study.weights(bank) and mode in study.VARIANTS:
            model.priors.online=deque(maxlen=plan['variants'][mode]['slots'])
        return original_restore(model,f,doc)
    with TemporaryDirectory(prefix='tt153-prefix-trace-') as tmp,patch.object(mpc,'play',wrapper),patch.object(course,'resume',resize):
        try:
            study.prior.banks.evaluate(args,bank,study.PLAN,Path(tmp)/'prefix-only.json.gz')
        except PrefixObserved:
            pass
    if not completed or completed['windows'][-1]['tick']!=max(WINDOWS):
        raise ValueError('No causal first divergence observation')
    completed.update(mode=mode,cpu_s=process_time()-start,bank=study._hash(study.weights(bank)))
    return completed


def lineage(index, window):
    full=window['candidates']; chain=[]
    while index is not None:
        candidate=full[index]; chain.append(dict(i=index,**candidate)); index=candidate.get('parent')
    return chain


def run(feeds,modes):
    p=study.checked(); c,data=study.exemplar()
    rows={k:d['rows'][j] for k,(d,j) in data.items()}
    for k in study.VARIANTS:
        f=study.ROOT/(k+'.json.gz')
        if f.exists():
            rows[k]=study._read(f)['rows'][0]
    saved=study._read(SOURCE) if SOURCE.exists() else dict(protocol=study._hash(study.PLAN),rows=[])
    if saved['protocol']!=study._hash(study.PLAN):
        raise ValueError('Changed lineage protocol')
    for mode in modes:
        if mode not in rows:
            raise ValueError('No corresponding paid actual event tape')
        if mode in {d['mode'] for d in saved['rows']}:
            continue
        receipt=read_one(mode,feeds,p,c,rows[mode]); saved['rows'].append(receipt)
        for w in receipt['windows']:
            w['selected_lineage']=lineage(w['selected'],w)
        study._write(SOURCE,saved)
        print(mode,'replayed',receipt['controls'],[(w['tick'],w['chosen_source'],w['selected_lineage'][-1] if w['selected_lineage'] else None)
                                                   for w in receipt['windows'][-3:]],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('modes',nargs='*',choices=('before','after',*study.VARIANTS))
    p.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    a=p.parse_args();run(a.feeds,a.modes or ['before','after'])
