"""Transfer test on frozen archived right arrivals without changing the opponent."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch

from . import (tt336_exact_later_repertoire as compare, tt360_high_vs_ordinary as control,
               tt363_local_invites as local)
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt366_harvest_right_transfer')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
ARCHIVES=(Path('artifacts/tt307_carried_transfer/before.json.gz'),
          Path('artifacts/tt328_continuous_feedback/stock.json.gz'),
          Path('artifacts/tt331_direct_preparation/entry.json.gz'),
          local.SOURCE,control.tape('fresh-entry'))
ENTRY=control.bank('entry')
BANK={'carried':control.bank('high'),'ordinary':control.bank('ordinary')}
MAX_LEG=12
MAX_CASES=4


def key(text):return sha256(('TT366|'+text).encode()).hexdigest()


def quadrant(receive,anchor):
    a=receive['xyz'];b=anchor['xyz']
    return f"{'inner' if a[0]<b[0] else 'outer'}-{'lower' if a[2]<b[2] else 'higher'}"


def distinct(rows):
    """One per geometry quadrant and one per physical source, then hashed fill."""
    used=set(); chosen=[]
    for name in ('inner-lower','inner-higher','outer-lower','outer-higher','fill'):
        pool=sorted((r for r in rows if r['release'] not in used and (name=='fill' or r['quadrant']==name)),
                    key=lambda r:r['allocation'])
        for r in pool:
            if r['release'] in used:continue
            chosen.append(r);used.add(r['release'])
            if len(chosen)>=MAX_CASES:return chosen
            if name!='fill':break
    return chosen


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Unchanged archival inputs')
        return p
    old=local.seal();p=_read(local.RESULT)
    if p['protocol_sha256']!=_hash(local.PLAN) or p['opens_active']:
        raise ValueError('Unqualified fallback stage is required for this alternative')
    for role, f in BANK.items():
        d=_read(f)
        if len(d['rows'])!=6 or d['checkpoint_sha256']!=_hash(local.GAME.weights(f)):
            raise ValueError(f'Actual original six-point checkpoint for {role} unavailable')
    readaway=[];all_ok=[];seen={s['arrival'] for s in p['rows']};summary={}
    stock_digest=_read(ENTRY)['rows'][-1]['memory']['after'];anchor=old['anchor_receive_line']
    for f in ARCHIVES:
        d=_read(f)
        if (d['mode']!='frozen' or len(d['rows'])!=len(d['cards']) or d['carry_sha256']!=_hash(ENTRY)):
            raise ValueError('Archived ordinary entry bank or whole roster changed')
        if any(r['memory']['before']!=stock_digest or r['memory']['after']!=stock_digest for r in d['rows']):
            raise ValueError('Not a frozen original stock course')
        counter=Counter()
        for c,r in zip(d['cards'],d['rows'],strict=True):
            asked={q['leg']:q for q in r['placements']['requested']}
            for o in r['placements']['delivered']:
                j=o['leg']
                if not j:continue
                counter['later_legal']+=1
                if not local.fits(o['receive_line']):continue
                counter['in_geometric_band']+=1
                receipt=local.exact.arrival(r['events'],o)
                physical=dict(source=str(f),release=c['id'],leg=j,receive_line=o['receive_line'],
                    actual_first_bounce=o['near_bounce']['location'],requested_first=asked[j]['target'],
                    selected=asked[j]['selected_target'],selected_sector=o['selected_sector'],receipt=receipt)
                why=None
                if receipt in seen or (c['id'],j) in ((15745,2),(6653,6)):
                    why='exact earlier study receipt'
                elif o['selected_sector']!='right':why='other stock target family'
                elif j>MAX_LEG:why='beyond prespecified archived budget depth'
                elif any(q['portfolio']!=local.ORIGINAL(c,q['leg']) for q in asked.values() if q['leg']<=j):
                    why='nonordinary prior or target draw'
                elif local.exact.h.high.later.feed_prefix(c,r,j) is None:why='no documented earned predecessor'
                if why:
                    readaway.append(dict(physical,excluded=why));counter['excluded']+=1;continue
                seen.add(receipt)
                all_ok.append(dict(physical,expect=receipt,ancestor=str(ENTRY),card=c,shot=r['shot'],class_='archived legal right',
                         cap=local.CAP,quadrant=quadrant(o['receive_line'],anchor),allocation=key(receipt)))
                counter['eligible']+=1
        summary[str(f)]=dict(counter)
    cases=distinct(all_ok)
    if not 2<=len(cases)<=MAX_CASES:raise ValueError('Too little distinct actually delivered ordinary support')
    pins=[Path(__file__),Path(compare.__file__),Path(local.__file__),local.PLAN,local.RESULT,*ARCHIVES,
          ENTRY,*BANK.values(),local.GAME.weights(ENTRY),*[local.GAME.weights(f) for f in BANK.values()]]
    seal=dict(schema='tt366-measured-ordinary-near-right-transfer-v1',pins={str(f):_hash(f) for f in pins},cases=cases,
              demand=dict(band=old['band'],same_reference_anchor=anchor,max_target_later_leg=MAX_LEG,max_cases=MAX_CASES),
              eligible_inventory=all_ok,excluded_inventory=readaway,complete_archive_denominators=summary,
              selection='Before any new actor trial, inventory all actual same-entry later legal stock right arrivals '
                        'inside the fixed TT363 measured geometry/velocity band. No filter uses target touch, score, '
                        'new bank behavior, target lever or comparison result. Limit to target leg 12 for cost and '
                        'exclude exact earlier TT361/362/363 receipts. Four possible x/height quadrants around the '
                        'measured 15745 reference, choose deterministic per-ball hashes one per distinct physical '
                        'release in each populated quota, then hash-fill if necessary.',
              inference='All four assigned points use the unmodified real TT273 opponent and original launch/card seed. '
                        'Use archived complete entry games directly. The other bank re-earns all preceding legal returns '
                        'through the original RGB and encoders, then switches only frozen earned rows. Keep all original '
                        'and new score vectors, all matches/mismatches/empty replies, measured receive line and contact '
                        'proof or native pre-touch path. Any earned gain needs actual own pay and real powered far '
                        'answer. The conditional TT360 ordinary-map comparison opens only after that exact advance. '
                        'These are new frozen bank applications to known archival physical arrivals, not fresh whole '
                        'game efficacy tests. Four whole TT273 points as primary cost cap.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,seal)
    print('TT366 assignment',[(r['release'],r['leg'],r['quadrant']) for r in cases],flush=True)
    return seal


def summary(c,result):
    j=c['leg'];ref,old,_=compare.archived(Path(c['source']),c['release'])
    s=local.exact.info(old,j);d=_read(Path(result['source_actions'][0]));active=d['rows'][0]
    x=next((o for o in active['placements']['delivered'] if o['leg']==j),None)
    z=next((q.get('tt366_witness') for q in active['tt278'] if q['leg']==j),None)
    at=bool(result['exact_target'] and result['exact_prev_award'] and x and local.fits(x['receive_line']))
    gain=bool(at and not s['paid'] and result['paid'] and result['powered_answer'])
    loss=bool(at and s['paid'] and s['answered'] and not result['paid'])
    origin=next(o for o in old['placements']['delivered'] if o['leg']==j)
    boundary=int(result['prior_switch_tick']) if result['prior_switch_tick'] is not None else None
    return dict(case=c,entry_target=s,entry_whole_score=[old['score'][k] for k in ('learner','opponent')],
                earlier_earned=old['actions'][:boundary]==active['actions'][:boundary] and result['exact_prev_award'],
                active=result,original_whole_tape_sha256=_hash(Path(c['source'])),release_right_witness=z,
                actual_same_local=at,powered_exact_gain=gain,exact_loss=loss,
                exact_receive_line=x and x['receive_line'],prior_actual_right_ball=origin,
                active_outcome_point_ended=active['events'][-1]['kind'] in ('point','timeout','let'))


def run(role):
    p=seal()
    if role=='ordinary' and (not RESULT.exists() or not _read(RESULT)['primary_complete'] or not _read(RESULT)['gains']):
        raise ValueError('No exact gain to justify the conditional associated practice comparison')
    got=_read(RESULT) if RESULT.exists() else dict(protocol_sha256=_hash(PLAN),roles={})
    if got['protocol_sha256']!=_hash(PLAN):raise ValueError('Mixed assignment receipts')
    finished=got['roles'].get(role,[])
    if [r['case'] for r in finished]!=p['cases'][:len(finished)]:raise ValueError('Incomplete practice order changed')
    for c in p['cases'][len(finished):]:
        k=c['leg'];orig=compare.teacher.old.Trace
        class Trace(orig):
            def result(self,placements,events):
                then=super().result(placements,events)
                for q,o in zip(then,placements['delivered'],strict=True):
                    if o['leg']==k:q['tt366_witness']=local.measure(self.arena,self,o)
                return then
        a,b=process_time(),perf_counter()
        with (patch.object(compare,'PLAN',PLAN),patch.object(compare,'ROOT',ROOT),patch.object(compare,'BANK',BANK),
              patch.object(compare.teacher.old,'Trace',Trace)):
            result=compare.branch(c,role)
        item=summary(c,result);item['compute']=[process_time()-a,perf_counter()-b]
        finished.append(item);got['roles'][role]=finished
        got['primary_complete']=len(got['roles'].get('carried',[]))==len(p['cases'])
        got['assigned']=len(p['cases']);got['independent_release_count']=len({r['release'] for r in p['cases']})
        got['gains']=[[r['case']['release'],r['case']['leg']] for r in got['roles'].get('carried',[]) if r['powered_exact_gain']]
        got['losses']=[[r['case']['release'],r['case']['leg']] for r in got['roles'].get('carried',[]) if r['exact_loss']]
        _write(RESULT,got)
        print('TT366',role,c['release'],k,item['actual_same_local'],item['entry_target']['paid'],
              result['paid'],result['powered_answer'],result['score'],flush=True)
    return got


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','carried','ordinary'));s=cli.parse_args().stage
    seal() if s=='seal' else run(s)
