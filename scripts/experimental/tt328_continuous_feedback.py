"""Independent full ordinary TT273 assessment of recurrent early partial feedback."""
from argparse import ArgumentParser
from collections import Counter
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import (tt286_expanded_flight_audit as coverage, tt301_rotated_releases as sources,
               tt323_partial_feedback as partial, tt321_relative_feedback as origin)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt328_continuous_feedback')
PLAN=ROOT/'protocol.json'
DEV=ROOT/'8751-plan.json'
STOCK=origin.stock
SOURCE=origin.earlier.SOURCE
CAP=STOCK.CAP
N=16
SEED=328021226


def draft_development(release=8751, *, out=DEV):
    old=partial.checked(); case=next(x for x in old['cards'] if x['card']['id']==release)
    p=dict(assessment=[case['card']],shots={str(release):case['shot']},case=case,cap=CAP,
           inputs={str(f):_hash(f) for f in (partial.PLAN, Path(case['source']),partial.ROOT/'partial.json.gz',SOURCE,
                                         STOCK.weights(SOURCE),Path(partial.__file__))})
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and _read(out)!=p:raise ValueError('Changed exact development comparison')
    if not out.exists():_write(out,p)
    return p


def checked(plan=PLAN):
    p=_read(plan)
    if any(_hash(Path(path))!=h for path,h in p['inputs'].items()):
        raise ValueError('A pinned assignment or declared actor/opponent source changed')
    return p


def seal():
    if PLAN.exists():return checked()
    base=partial.checked(); ref=sources.reference; raw=ref.measured_launches(ref.FEEDS)
    _,_,seeds,denied,bounds,_=ref.candidate_pool()
    paths=sorted(STOCK.manifests(before=328))
    required=tuple(next(p for p in paths if p.name=='protocol.json' and p.parent.name.startswith(f'tt{i}_'))
                   for i in (318,325,326))
    for path in paths:
        for c in STOCK.fresh.records(_read(path)):
            i=c.get('id',c.get('release'))
            if i in raw:denied.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    d=_read(origin.DAT); denied.update(d['support']['train_releases']);denied.update(d['support']['held_releases'])
    denied.update(x['card']['id'] for x in base['cards'])
    available=sources.eligible(raw,denied,bounds)
    if len(available)<N:raise ValueError('Too few truly independent ordinary measurements inside the unchanged envelope')
    # Stratify by observed source lateral position (not a simulated outcome). Actual shots and
    # reply options will be unconstrained ordinary draws. No commissioning pass filters invitations.
    order=sorted(available,key=lambda r:sources.rotate(raw[r])['pos_x']); rng=np.random.default_rng(SEED)
    selected=[int(x) for band in np.array_split(order,4) for x in rng.choice(band,N//4,replace=False)]
    rng.shuffle(selected)
    def unique_seed():
        while (k:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(k);return k
    cards=[dict(sources.card(i,'full',j,unique_seed()),opening='random',profile='reach',reply_seed=unique_seed())
           for j,i in enumerate(selected)]
    pin=(partial.PLAN,origin.DAT,Path(partial.__file__),SOURCE,STOCK.weights(SOURCE),ref.FEEDS,
         STOCK.COURSE.OPTIC,Path(STOCK.opponent.__file__),STOCK.opponent.ATLAS,STOCK.opponent.ROUTES,
         *STOCK.opponent.OFFER_SOURCES,*required)
    p=dict(schema='tt328-independent-continuous-ordinary-1',seed=SEED,assessment=cards,cap=CAP,
           measurements={str(i):raw[i] for i in selected},shots={str(i):sources.rotate(raw[i]) for i in selected},
           available_unique_recordings=len(available),excluded_measurement_ids=sorted(denied),
           historical_manifest_sha256={str(f):_hash(f) for f in paths},bounds=bounds.tolist(),
           inputs={str(f):_hash(f) for f in pin},
           formulation='Sixteen independent previously unassigned physical measurements, rotated by pi about the table '
             'vertical into the approved ordinary six-coordinate envelope. Four sample positions per preparation '
             'lateral quartile, permutation and two independent new seeds pinned. No ball/offer preview, score '
             'condition, altered far placement or substitution. Same nominal actor and entrance bank per pair. '
             'One treatment uses TT323 early partial feedback in each receive, rearmed only on a public own paid '
             'landing. No trained risk veto and no writes to either reference movement archive. Every point '
             'plays to natural native end or the original 240-alternating-return cap.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT328 sealed',len(available),[c['id'] for c in cards],flush=True)
    return p


class EpisodeParticipant:
    """An opening-identical TT323 participant with public score-driven rearming."""
    def __init__(self,arena,data,envelope,stride,low,high,*,controller=partial.Partial):
        self.active=controller(arena,data,envelope,stride,low,high,False)
        self.offset=0;self.episodes=[];self.rearms=[]
        self.first_public_score=True

    def action(self,tick,eye,x,q,ref,current,notes):
        if self.active.end is not None:
            return current  # inactive episode input would simply return the same stock reference
        return self.active.action(tick,eye,x,q,ref,current,notes[self.offset:])

    def episode(self,closed=None):
        a=self.active
        return dict(cue=a.cue,end=a.end,own_reward_rearm_tick=closed,changed=a.changes,
                    p95_extra_active_ms=float(np.quantile(a.timings,.95))*1000 if a.timings else None)

    def own_paid(self,tick,notes):
        # The measured release itself can supply the first public score event. Ignore it when no
        # causal receive or ordinary search started so the original TT323 first-action parity holds.
        if self.first_public_score:
            self.first_public_score=False
            if self.active.cue is None and not notes[self.offset:]:return
        self.episodes.append(self.episode(tick));self.rearms.append(tick);self.offset=len(notes)
        a=copy(self.active);a.old=None;a.old_frame=None;a.cue=None;a.sel=None;a.end=None
        a.reasons=Counter();a.trace=[];a.changes=[];a.timings=[];a.dry_full=None
        self.active=a

    def document(self):
        return dict(public_own_reward_rearms=self.rearms,episodes=self.episodes+[self.episode()])


def run(role, *,plan=PLAN,folder=ROOT,participant=EpisodeParticipant):
    p=checked(plan); tape=folder/(role+'.json.gz'); data=_read(origin.DAT)
    env=partial.checked()['physical_envelope'];roster=p['assessment'];engine=STOCK.MP.play
    i=len(_read(tape)['rows']) if tape.exists() else 0
    def measurements(f):
        if Path(f)!=STOCK.FEEDS:raise ValueError('Wrong ordinary source')
        return {int(k):v for k,v in p['shots'].items()}
    def instrument(*args,**kw):
        nonlocal i
        a,stride,lo,hi,c,shot,pl=(args[k] for k in (0,3,4,5,7,8,10))
        if c!=roster[i] or shot!=p['shots'][str(c['id'])]:raise ValueError('Changed assigned launch')
        servo=participant(a,data,env,stride,lo,hi) if role=='feedback' else None
        orig,advance=pl.step,a.exchange; tick=-1
        def step(t,eye,x,q,ref,base):
            nonlocal tick
            tick=t; current=orig(t,eye,x,q,ref,base)
            return servo.action(t,eye,x,q,ref,current,pl.notes)
        def exchange(*b,**kw):
            result=advance(*b,**kw)
            own_score=sum(e['kind']=='legal_return' and e['side']==1 for e in result[-1]['events'])
            if own_score:servo.own_paid(tick,pl.notes)
            return result
        if servo:
            with patch.object(pl,'step',step),patch.object(a,'exchange',exchange):row=engine(*args,**kw)
        else:row=engine(*args,**kw)
        row['tt328']=servo.document() if servo else dict(episodes=[],public_own_reward_rearms=[])
        for ep in row['tt328']['episodes']:
            for q in ep['changed']:
                if np.max(abs(np.asarray(row['actions'][q['tick']][:5])-q['issued']))>1e-7:
                    raise ValueError('The inferred changed action did not correspond to physical commands')
        i+=1
        print(role,i,c['id'],row['score']['learner'],row['score']['opponent'],
              [len(ep['changed']) for ep in row['tt328']['episodes']],flush=True)
        return row
    folder.mkdir(parents=True,exist_ok=True)
    with (patch.object(STOCK.MP,'play',instrument),patch.object(STOCK.MP,'measured_launches',measurements),
          patch.object(STOCK,'checked',lambda:p),origin.fast.enabled()):
        STOCK.evaluate(role=role,plan=plan,path=tape,source=SOURCE,draw_count=len(roster))
    return finished(role,plan,folder)


def finished(role,plan=PLAN,folder=ROOT):
    p=checked(plan);tap=folder/(role+'.json.gz');d=_read(tap);w=STOCK.weights(tap)
    if (d['cards']!=p['assessment'] or len(d['rows'])!=len(d['cards']) or d['cap']!=CAP or
        d['plan_sha256']!=_hash(plan) or d['checkpoint_sha256']!=_hash(w) or d['carry_sha256']!=_hash(SOURCE)):
        raise ValueError('Wrong or unfinished matched assessment')
    with np.load(STOCK.weights(SOURCE)) as a,np.load(w) as b:
        if not all(np.array_equal(a[k],b[k]) for k in ('states','goals','tags')):
            raise ValueError('A frozen comparison wrote to the ordinary prior')
    return d


def development_report(*,plan=DEV,folder=ROOT/'8751',compare_short=True):
    p=checked(plan); docs={role:finished(role,plan,folder) for role in ('stock','feedback')}
    m={role:d['rows'][0] for role,d in docs.items()}; old=origin.source_row(p['case']); a,b=m['stock'],m['feedback']
    first=next((e['changed'][0]['tick'] for e in b['tt328']['episodes'] if e['changed']),None)
    x=b['placements']['delivered'][0];pfx=dict(first_changed_tick=first)
    if a['actions']!=old['actions'] or digest_json(a['events'])!=digest_json(old['events']):
        raise ValueError('Unmodified original whole point failed to reproduce')
    if first is None or a['actions'][:first]!=b['actions'][:first]:raise ValueError('No changed actual initial authority or pre-branch mismatch')
    if compare_short:
        short=next(r for r in _read(partial.ROOT/'partial.json.gz')['rows'] if r['shot']['id']==p['case']['card']['id'])
        initial_stop=next(e['time'] for e in b['events'] if e['kind']=='legal_return' and e['side']==1 and e['time']>x['near_contact']['time'])
        tick=int(np.ceil(initial_stop/partial.DT-1e-9)); events=lambda z:[e for e in z['events'] if e['time']<=initial_stop+1e-9]
        if b['actions'][:tick]!=short['actions'][:tick] or digest_json(events(b))!=digest_json(events(short)):
            raise ValueError('Continuous actor differs from TT323 development through actual first paid landing')
        pfx.update(exact_initial_through_own_landing=initial_stop,identical_controls_to=tick)
    if arrival(b['events'],x)!=p['case']['exact_input']:raise ValueError('Same exact opening did not carry to continuous point')
    from .tt278_fresh_cell_transfer import replay_record
    result={role:replay_record(role,docs[role],row) for role,row in m.items()}
    _write(folder/'comparison.json',dict(first_parity=pfx,whole_points=result,
        feedback_episodes=b['tt328'],source_plan_sha256=_hash(plan)))
    print(first,{role:r['score']['learner'] for role,r in result.items()},flush=True)


def videos(folder=ROOT/'8751',shot=8751):
    for role,name in (('stock','Stock control'),('feedback','Early partial feedback')):
        coverage.movie(folder/(role+'.json.gz'),folder/role,name+'  |  Complete ordinary point',shot=shot)


def report():
    p=checked();roles={k:finished(k) for k in ('stock','feedback')};sides={};changing=[]
    calibration=coverage.coverage.calibration()
    for role,d in roles.items():
        path=ROOT/(role+'.json.gz'); dst=ROOT/'coverage'/(role+'.json.gz')
        if not dst.exists():coverage.audit_file(path,dst)
        ledger=_read(dst)
        if ledger['source_sha256']!=_hash(path):raise ValueError('Physical ledger does not correspond to finished assessment')
        rows=d['rows']; counts=Counter(); own=[];far=[]; spatial=[]; absent=[]; latencies=[]
        for a,b in zip(ledger['games'],rows,strict=True):
            own.append(b['score']['learner']);far.append(b['score']['opponent']);counts['no_legal_opening']+=not b['placements']['delivered']
            for q in a['requests']:
                counts[q['proof'] if q['delivery'] else q['outcome']]+=1
                if q['delivery']:spatial.append((a['id'],q['xyz'],q['paid']))
                else:absent.append(dict(id=a['id'],leg=q['leg'],reason=q['outcome']))
            n_later=0
            for j,ep in enumerate(b['tt328']['episodes']):
                if ep['changed']:counts['changed_receives']+=1;n_later+=bool(j)
                if ep['p95_extra_active_ms'] is not None:latencies.append(ep['p95_extra_active_ms'])
            counts['later_receives_with_real_changed_commands']+=n_later
            counts['points_with_later_changed_commands']+=bool(n_later)
        sides[role]=dict(own=own,far=far,total=[sum(own),sum(far)],median=float(np.median(own)),longest=max(own),
                         thresholds={str(k):sum(q>=k for q in own) for k in (5,15,30,100)},
                         zero=sum(q==0 for q in own),physical_counts=dict(counts),
                         requests_without_legal_delivery=absent,
                         median_episode_active_p95_extra_ms=float(np.median(latencies)) if latencies else None,
                         actual_physical_spatial_coverage=coverage.coverage.analyze(calibration,spatial,coverage.coverage.GRIDS[0]),
                         exact_contact_pay=sum(q['paid'] for g in ledger['games'] for q in g['requests'] if q['delivery']),
                         sampled_primary_x_height_cells=len({(int(np.floor(o['xyz'][0]/.1)),int(np.floor(o['xyz'][2]/.05)))
                                        for g in ledger['games'] for o in g['requests'] if o['delivery'] and o['xyz'] is not None}))
    for c,a,b in zip(p['assessment'],roles['stock']['rows'],roles['feedback']['rows'],strict=True):
        same=STOCK.same_offers(a,b);deltas=[r['score']['learner'] for r in (a,b)]
        changing.append(dict(id=c['id'],own=deltas,exact_arrivals=same,
                             feedback_changed_episodes=sum(bool(x['changed']) for x in b['tt328']['episodes'])))
    delta=[r['own'][1]-r['own'][0] for r in changing]
    i=int(np.argmax(abs(np.asarray(delta)))); transitions=Counter(tuple(q['near_paid']) for r in changing for q in r['exact_arrivals'])
    out=dict(protocol_sha256=_hash(PLAN),roles=sides,paired=STOCK.paired_delta(delta),
             excluding_largest=STOCK.paired_delta(delta[:i]+delta[i+1:]),largest_effect_removed_id=changing[i]['id'],
             exact_pay_transitions=[[*k,v] for k,v in sorted(transitions.items())],rows=changing)
    _write(ROOT/'results.json',out);print({k:v['total'] for k,v in sides.items()},out['paired'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','stock','feedback','dev-stock','dev-feedback','dev-report','videos','report'))
    s=parser.parse_args().stage
    if s=='seal':seal()
    elif s=='report':report()
    elif s=='dev-report':development_report()
    elif s=='videos':videos()
    elif s.startswith('dev-'):
        draft_development();run(s.removeprefix('dev-'),plan=DEV,folder=ROOT/'8751')
    else:seal();run(s)
