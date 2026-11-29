"""Conditionally factor the one-point reward on the exact TT152 fresh assignments."""

import argparse
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import tt153_memory_factorial as source
from .tt111_course_report import paired_delta, summarize

ROOT = source.ROOT
PLAN = ROOT / 'fresh-protocol.json'
GATE = ROOT / 'fresh-gate.json'
prior, _read, _write, _hash = source.prior, source._read, source._write, source._hash
ORIGINAL = {'before': (prior.CONTROLS['fresh'], source.PRE),
            'after': (prior.ROOT / 'fresh-after.json.gz', source.POST)}


def conditions():
    return ORIGINAL | {k: (ROOT/f'fresh-{k}.json.gz', ROOT/f'{k}-bank.json') for k in source.VARIANTS}


def design(feeds):
    source.checked()
    original = _read(prior.PLAN)
    assigned = _read(prior.comparison.PLAN)['practice']
    earlier = original['known'] + [_read(source.POST)['cards'][0]]
    cards = original['fresh']
    if len(cards) != 24 or assigned[:24] != cards:
        raise ValueError('Need the same first 24 originally assigned fresh releases')
    launches = source.mpc.measured_launches(feeds)

    def fingerprint(c):
        return tuple(sorted((k,v) for k,v in launches[c['id']].items() if k != 'id'))

    for key in (lambda c:c['id'], lambda c:c['key'], lambda c:(c['seed'], c['reply_seed']), fingerprint):
        fresh = {key(c) for c in cards}
        if len(fresh) != 24 or fresh & {key(c) for c in earlier}:
            raise ValueError('Duplicated release, physical launch, opponent stream, or case key')
    return dict(schema='tt153-conditionally-extend-membership-factorial-1', practice=cards,
                input_sha256={str(f):_hash(f) for f in (source.PLAN,prior.PLAN,prior.comparison.PLAN,feeds)},
                control_paths={k:str(v[0]) for k,v in ORIGINAL.items()},
                variants=list(source.VARIANTS), n=24, excluded=[c['id'] for c in earlier],
                rules=dict(advance='Only if the completed TT152 after bank independently exceeds before in total own legal returns AND strictly more individual fresh games lengthen than shorten.',
                           gate_report='Retain own/TT37 payments and exact matching far-contact plus near-bounce outcomes, including rescues/losses and those with changed actual joint controls.',
                           conduct='On advance play every assigned game under each of the two exact frozen counterfactual memberships; no new control games, no further selection. Reuse TT152 exact native before and after. Otherwise run neither variant. Direct scored regulation points only.'))


def seal(feeds):
    spec=design(feeds)
    if PLAN.exists() and _read(PLAN)!=spec:
        raise ValueError('Changing the fresh factorial extension')
    _write(PLAN,spec)
    print('sealed independent first 24 and positive total/positive game-pairs gate',flush=True)


def load_complete(path, bank, cards):
    d=_read(path)
    if d['cards']!=cards or len(d['rows'])!=len(cards):
        raise ValueError(f'Incomplete or different assigned game roster {path}')
    expected=_read(bank)['rows'][-1]['memory']['after']
    for c,r in zip(cards,d['rows'],strict=True):
        source.validate(c,r)
        if r['memory']['before']!=expected or r['memory']['after']!=expected:
            raise ValueError('Fresh comparison cannot permit memory updates')
    return d


def matching(a,b,cards):
    # Counts from the actual physical previously audited courses, not model rollouts.
    for x,y in zip(a,b,strict=True):
        if x['shot']!=y['shot']:
            raise ValueError('Not the same measured physical release')
    x=summarize(cards,a); y=summarize(cards,b)
    deltas=paired_delta([v['score']['learner']-u['score']['learner'] for u,v in zip(a,b,strict=True)])
    shared=source.matched_subset(a,b)
    by_game=[source.matched_subset([u],[v]) for u,v in zip(a,b,strict=True)]
    return dict(before=x,after=y,delta=deltas,matched=shared,
                literal_rescue_games=sum(g['outcomes'].get('0_to_1',0)>0 for g in by_game),
                literal_loss_games=sum(g['outcomes'].get('1_to_0',0)>0 for g in by_game))


def eligible(feeds):
    spec=_read(PLAN)
    if spec!=design(feeds):
        raise ValueError('Changed sealed extension or input')
    cards=spec['practice']
    controls={k:load_complete(f,b,cards) for k,(f,b) in ORIGINAL.items()}
    if controls['before']['ready']!=controls['after']['ready']:
        raise ValueError('Different body reset under the ordinary controls')
    result=matching(controls['before']['rows'],controls['after']['rows'],cards)
    measured=result['delta']
    gate=dict(protocol=_hash(PLAN),control_sha256={k:_hash(v[0]) for k,v in ORIGINAL.items()},
              advance=measured['sum']>0 and measured['better']>measured['worse'],fresh=result)
    if GATE.exists() and _read(GATE)!=gate:
        raise ValueError('Different sealed eligibility inputs or verdict')
    _write(GATE,gate)
    print('advance',gate['advance'],'games',len(cards),'delta',measured,'shared',result['matched'],flush=True)
    return gate


def play(stage, feeds):
    if not eligible(feeds)['advance']:
        raise ValueError('Presealed fresh transfer gate failed; do not run either arm')
    spec=source.checked(); size=spec['variants'][stage]['slots']
    dest,bank=conditions()[stage]
    cards=_read(PLAN)['practice']
    if dest.exists() and len(_read(dest)['rows'])==len(cards):
        load_complete(dest,bank,cards)
        return
    original=source.course.resume

    def resized(actor,file,doc):
        if file in (source.weights(bank),source.weights(dest)):
            actor.priors.online=deque(maxlen=size)
        return original(actor,file,doc)

    args=SimpleNamespace(mode='frozen',deck='practice',n=len(cards),feeds=feeds,cap=240,resume=dest.exists())
    with patch.object(source.course,'resume',resized):
        prior.banks.evaluate(args,bank,PLAN,dest)
    load_complete(dest,bank,cards)


def report(feeds):
    gate=eligible(feeds)
    if not gate['advance']:
        if any(conditions()[k][0].exists() for k in source.VARIANTS):
            raise ValueError('Result exists outside the sealed eligibility rule')
        return
    cards=_read(PLAN)['practice']
    check={k:load_complete(f,b,cards) for k,(f,b) in conditions().items()}
    if any(r['ready']!=check['before']['ready'] for r in check.values()):
        raise ValueError('Changed native body start')
    refs={name:d['rows'] for name,d in check.items()}
    scores={k:[r['score']['learner'] for r in rr] for k,rr in refs.items()}
    out=dict(gate=_hash(GATE), control_sha256={k:_hash(v[0]) for k,v in conditions().items()},
             comparisons={f'{a}->{b}':matching(refs[a],refs[b],cards) for a,b in
                          [('before','after'),('before','add-only'),('before','evict-only'),('evict-only','after'),('add-only','after')]},
             interaction=paired_delta([d-b-c+a for a,b,c,d in zip(scores['before'],scores['add-only'],scores['evict-only'],scores['after'],strict=True)]),
             counts=[dict(id=c['id'],sides={k:[rr[i]['score']['learner'],rr[i]['score']['opponent']] for k,rr in refs.items()}) for i,c in enumerate(cards)])
    _write(ROOT/'fresh-factorial.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','gate','report',*source.VARIANTS))
    p.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    a=p.parse_args()
    if a.stage=='seal': seal(a.feeds)
    elif a.stage=='gate': eligible(a.feeds)
    elif a.stage=='report': report(a.feeds)
    else: play(a.stage,a.feeds)
