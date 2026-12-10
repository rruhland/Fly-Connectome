"""Protect the first eligible receive, then use the frozen TT528 learned correction."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import tt528_next_receipt as S,tt528_credit_report as report
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt532_protected_selector');PLAN=ROOT/'protocol.json'
DEV=ROOT/'development.json';HELD=ROOT/'fresh.json'
SEED=5320603;RESIDUE=9

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed source or frozen decision')
        return p
    orig=S.seal();control=_read(S.MODEL);d=orig['decks']['held']
    if control['selected_context'] is None:raise ValueError('Need original learned TT528 context')
    pool,raw=S.MATCH.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    g=S.C.NEAR.source.G;files=set(g.manifests(before=532))
    for z in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if z==ROOT:continue
        for k in ('**/protocol.json','*plan.json','*allocation*.json','**/streak-*.json.gz','**/stream-*.json.gz','**/new-*-original.json.gz'):
            files.update(z.glob(k))
    def extract(obj):
        if isinstance(obj,dict):
            yield obj
            for k in ('decks','practice','held','reserve','fresh'):
                r=obj.get(k)
                if isinstance(r,dict):yield from extract(r)
            if 'decks' not in obj and all(isinstance(r,dict) for r in obj.values()):
                for r in obj.values():yield from extract(r)
    for f in sorted(files):
        q=_read(f)
        for p in g.fresh.records(q):
            i=p.get('id',p.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(p[z] for z in ('seed','reply_seed') if isinstance(p.get(z),int))
        for z in extract(q):
            r=z.get('continuation_ids',[])
            if isinstance(r,list) and len(r)<=256:deny.update(i for i in r if isinstance(i,int))
    fp=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    seen={fp(i) for i in deny if i in raw};rng=np.random.default_rng(SEED)
    ids=[]
    for j in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits) if i%16==RESIDUE)):
        i=int(j);h=fp(i)
        if h not in seen:seen.add(h);ids.append(i)
        if len(ids)==48:break
    if len(ids)!=48:raise ValueError('Not enough completely fresh measured serve states')
    def seed():
        while (x:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(x);return x
    cards=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
                exposure=('compact','lateral')[j%2],reply_seed=seed()) for j,i in enumerate(ids[:24])]
    fresh=dict(assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},
               continuation_ids=ids[24:],seed=SEED+600000,fingerprints={str(i):fp(i) for i in ids})
    source=[S.path('held','stock',i) for i in range(len(d['assessment']))]
    deps=[Path(__file__),Path(S.__file__),S.PLAN,S.MODEL,report.RESULT,Path(S.shadow.__file__),
          Path('artifacts/tt530_role_crossover/fresh/protocol.json'),*source]
    p=dict(schema='tt532-first-eligible-stock-plus-frozen-tt528',residue=RESIDUE,frozen_context=control['selected_context'],
        decks=dict(development=d,fresh=fresh),pins={str(f):_hash(f) for f in deps},
        intervention='Before any possible original TT528 decision on each new normal point, reserve stock on its first causally visible eligible receipt. This skipped stock is not a treatment window, so it does not reserve another stock reply. Every actually enrolled subsequent receipt (including stock outside the learned context) follows frozen TT528 causality and next-stock restoration. Only optical/phase/previously published legal award fields decide eligibility.',
        development='Re-run the unchanged TT528 16 held assignments as explicitly reused development. Existing stock traces stay immutable. Exact original issued commands and referee history through first received score or fault are required. Reusing the same incoming card does not match later induced replies.',
        advancement='At least one material later change and all previously legal physical openings exact with no extra zero streaks. Primary advance on higher median and at least as many complete score gains as losses. Alternate advance only with median at least tied, >=3 more streak gains than losses, and at least one exact changed-window following rescue net of following losses. No extra tuning.',
        fresh='24 unrelated new full streak pairs only when the above registered development criterion clears. Freeze before new outcomes. Report individually across both selected widths and all no-feeds/point wins/arm faults.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p

class Protected(S.Player):
    def __init__(self,*a,**k):
        super().__init__(*a,**k);self.first_protected=None
    def command(self,t,x,q,ref,*rails):
        c=self.credit
        if (self.first_protected is None and c.eligible() and
                S.older.phase_on_this_clock(self.arm.prior,x)>0 and S.C.admitted(x)):
            self.first_protected=dict(receipt=c.far,t=t,optics=x.tolist(),encoder=q.tolist(),reference=ref.tolist())
            if self.arm.enabled or self.arm.nominal_reference is not None:raise ValueError('Alternate ran before protected first receipt')
            c.last_open=c.far
        return super().command(t,x,q,ref,*rails)

def point(card,shot,role,i,n,count,mode):
    if role=='stock':return S.point(card,shot,role,i,n,count,None)
    out=[]
    def build(*a,**k):
        v=Protected(*a,**k);out.append(v);return v
    with patch.object(S,'Player',build):
        d=S.point(card,shot,'learned',i,n,count,mode)
    if len(out)!=1:raise ValueError('Need one actual actor')
    q=out[0].first_protected
    if q and d['windows'] and q['receipt']>=d['windows'][0]['receipt']:raise ValueError('Protected eligible receipt got an option')
    if q is None and d['windows']:raise ValueError('Later-only actor did not protect first receipt')
    d['protected_first_eligible']=q
    return d

def outfile(stage,role,i):return ROOT/f'{stage}-{i:02d}-{role}.json.gz'

def run(stage,role,core,part,parts):
    p=seal();d=p['decks'][stage]
    if stage=='fresh':
        evidence=_read(DEV)
        if evidence['protocol_sha256']!=_hash(PLAN) or not evidence['advance']:
            raise ValueError('Fresh allocation remains unopened')
    S.C.worker([core])
    for i in range(part,len(d['assessment']),parts):
        f=outfile(stage,role,i)
        q=_read(f) if f.exists() else dict(protocol=_hash(PLAN),stream=i,stage=stage,role=role,
                                    points=[],complete=False,returns=0)
        if q['protocol']!=_hash(PLAN):raise ValueError('Changed opponent or treatment source')
        S.MATCH.verify_stream(q,d,i)
        while not q['complete']:
            n=len(q['points'])
            if n and q['points'][-1]['reason']=='timeout':raise ValueError('Native unresolved record preserved')
            card,shot=S.MATCH.serve(d,i,n);r=point(card,shot,role,i,n,q['returns'],p['frozen_context'])
            q['points'].append(r);q.update(complete=r['reason']=='arm_fault',returns=r['closing_count'])
            S.MATCH.verify_stream(q,d,i);_write(f,q)
            if r['reason']=='timeout':raise ValueError('Native unresolved record preserved')
        print('TT532',stage,role,i,d['assessment'][i]['id'],q['returns'],
              sum(z['option_changed_controls']>0 for t in q['points'] for z in t['windows']),flush=True)

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','development','fresh'))
    a.add_argument('--role',choices=('stock','protected'),default='protected');a.add_argument('--core',type=int,default=2)
    a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=2);r=a.parse_args()
    if r.stage=='seal':seal()
    else:
        if r.stage=='development' and r.role!='protected':raise ValueError('Reuse archived ordinary development tapes')
        run(r.stage,r.role,r.core,r.part,r.parts)
