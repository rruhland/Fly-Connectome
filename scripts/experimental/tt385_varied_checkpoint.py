"""Use the archived upper-varied earned bank on the unchanged full TT381 benchmark."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import tt352_high_learning as h, tt360_high_vs_ordinary as control
from . import tt381_joint_height_opponent as match, tt381_joint_height_report as physics, tt381_play as benchmark
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt385_varied_checkpoint')
PLAN=ROOT/'protocol.json'
HIGH=h.tape('live')
ORDINARY=match.SOURCE
G=match.G
ROLES=('mixed','ordinary')


def tape(role):return ROOT/(role+'-high-trained.json.gz')


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Sealed causal candidate or physical benchmark changed')
        return p
    old=match.seal();mixed=h.finished(HIGH,h.N); plain=control.verify_role('ordinary-train')
    if (mixed['cards']!=plain['cards'] or mixed['carry_sha256']!=plain['carry_sha256'] or
        mixed['carry_sha256']!=_hash(h.SOURCE) or any(r['tt352']['mode']!='mixed' for r in mixed['rows'])):
        raise ValueError('The six completed physical courses must share their accepted starting model and exact draw assignments')
    examined={c['id'] for c in old['full_active']['assessment']}
    if examined&{q['id'] for q in mixed['cards']}:raise ValueError('Actual practice and frozen benchmark releases overlap')
    used=[Path(__file__),Path(benchmark.__file__),Path(physics.__file__),match.PLAN,match.ROOT/'active-plan.json',
          match.ROOT/'results.json',h.PLAN,control.PLAN,h.SOURCE,G.weights(h.SOURCE),HIGH,G.weights(HIGH),
          ORDINARY,G.weights(ORDINARY),*(match.ROOT/(k+'.json.gz') for k in ROLES),
          *(match.ROOT/(k+'.npz') for k in ROLES),Path('artifacts/tt366_harvest_right_transfer/results.json')]
    p=dict(schema='tt385-frozen-varied-practice-vs-ordinary-six-on-mixed-and-ordinary-full-points',
           pins={str(f):_hash(f) for f in used}, candidate=str(HIGH),existing_control=str(ORDINARY),
           identical_prior_practice_raw_ids=[q['id'] for q in mixed['cards']],benchmark=old['full_active']['assessment'],
           selected_before_candidate_outputs=True,
           rationale='TT352 is the only recent one-bank height-variation counterpart to TT360 with the same actual six '
                     'practice starts, initial bank and seeds. Its activated upper-ball course produced genuinely varied '
                     'native experience and earlier exact low/right rescues, so there is real transfer potential. This is '
                     'not presumed to be the better ordinary bank. Its prior pure ordinary performance was mixed. '
                     'Neither its bank nor controller is modified, merged with another bank, or selected by the eight TT381 results.',
           method='Primary frozen candidate vs previously recorded ordinary-practice control on all eight unchanged TT381 '
                  'mixed points. Secondary same contrast on all eight ordinary points to see whether any gain is specific '
                  'to later-shot variation. Same measured openings, full reactive rules, all physical failed far plans, '
                  'touches, misses and native end states kept. No new training, tuning or outcome-dependent selection. '
                  'Learning histories have equal assigned points, NOT equal realized legal receipts or fragment counts. '
                  'Same-start score differences after distinct legal strokes do not mean identical downstream arrivals move. '
                  'Report median, startwise wins/losses, five-or-more, largest-pair sensitivity and actual matched paid '
                  'outcomes, later real height receipts and responses. Treat the secondary comparison separately.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT385 sealed original high-varied FIFO only',str(HIGH),[c['id'] for c in p['benchmark']],flush=True)
    return p


def play(role):
    seal(); return benchmark.play(HIGH,tape(role),role)


def summarize(role,p):
    control_file=match.ROOT/(role+'.json.gz'); var=tape(role)
    a,b=(h.finished(f,match.N) for f in (control_file,var)); docs={'ordinary_trained':a,'high_varied_trained':b}
    cohorts={k:physics.summary([physics.ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)]) for k,d in docs.items()}
    if (any(d['cards']!=p['benchmark'] or d['plan_sha256']!=_hash(match.ROOT/'active-plan.json') or d['mode']!='frozen'
            for d in docs.values()) or a['carry_sha256']!=_hash(ORDINARY) or b['carry_sha256']!=_hash(HIGH)):
        raise ValueError('Compared a different frozen model, role or measured deck')
    same=[]; margins=[]; signs=Counter();firsts={}
    def offers(d):return [v for v in d['placements']['delivered']]
    for x,y in zip(a['rows'],b['rows'],strict=True):
        k=x['shot']['id'];diff=first_diff(x,y); xa=offers(x); ya=offers(y)
        index={(o['leg'],h.arrival(x['events'],o)):o for o in xa}
        for v in ya:
            arrival=h.arrival(y['events'],v);leg=v['leg']; older=index.get((leg,arrival))
            if older is None:continue
            pay=[bool(o['near_landed']) for o in (older,v)]
            answered=[z and any(q['leg']==leg+1 for q in rr) for z,rr in zip(pay,(xa,ya),strict=True)]
            through_equal=diff is None or diff>=v['far_contact']['step']; case=dict(id=k,leg=leg,physical_receipt=arrival,
                            paid=pay,powered_answer=answered,strict_prior_controls=through_equal,
                            contact_center=[(q['near_contact'] or {}).get('ball') for q in (older,v)])
            same.append(case)
            if through_equal:signs[''.join(str(int(b)) for b in pay)]+=1
        firsts[str(k)]=dict(first_command_change=diff,sole_missing_opening=[not xa,not ya],
                            first_physical_opening_exact=bool(not xa and not ya or xa and ya and
                            h.arrival(x['events'],xa[0])==h.arrival(y['events'],ya[0])))
        margins.append(y['score']['learner']-x['score']['learner'])
    comparative=dict(own_paired_delta=G.paired_delta(margins),signed_by_release=margins,
                     without_largest_effect=sum(margins)-max(margins,key=abs),actual_equal_offer_grades=dict(signs),
                     preserved_opening_or_missing=firsts,same_receptions=same,
                     same_ball_new_powered=[q for q in same if q['strict_prior_controls'] and not q['paid'][0] and q['powered_answer'][1]],
                     same_ball_earlier_powered_lost=[q for q in same if q['strict_prior_controls'] and q['powered_answer'][0] and not q['powered_answer'][1]])
    return dict(cohorts=cohorts,per_release_comparison=comparative,scored_files={k:str(f) for k,f in zip(docs,(control_file,var))},
                scored_hashes={str(f):_hash(f) for f in (control_file,var,G.weights(control_file),G.weights(var))})


def report():
    p=seal();roles={r:summarize(r,p) for r in ROLES}
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),full=roles))
    for r,v in roles.items():
        for role,q in v['cohorts'].items():print('TT385',r,role,q['own'],q['far'],q['median'],q['at_least_five'],flush=True)
        print(v['per_release_comparison']['own_paired_delta'],flush=True)
    return roles


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('phase',choices=('seal',*ROLES,'report'));k=s.parse_args().phase
    (seal if k=='seal' else report if k=='report' else lambda:play(k))()
