"""Check whether missing public observations abandon a still-buffered legal plan."""
from collections import Counter
from pathlib import Path
from time import process_time,monotonic

import numpy as np

from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt224_forecast_audit')
PUBLIC=Path('artifacts/tt75/forward-only/fresh-stock.json.gz')
CREDIT=tuple(Path(p) for p in ('artifacts/tt198_reused_motion_credit/live.json.gz',
    'artifacts/tt204_confirmed_reuse_outcomes/actual.json.gz'))


def credit_scope(path):
    doc=_read(path);counts=Counter();late=[]
    for slot,row in enumerate(doc['rows']):
        for note in row['searches']:
            if 'reuse_outcome' not in note:
                continue
            item=note['reuse_outcome'];now=note['tick']/60.;impact=None
            if item['paid']:
                pay=next((e for e in row['events'] if e['kind']=='legal_return' and e.get('side')==1 and e['time']>now),None)
                if pay:
                    hits=[e for e in row['events'] if e['kind']=='contact' and e.get('side')==1 and e['time']<pay['time']]
                    impact=hits[-1] if hits else None
            else:
                offered=[o for o in row['placements']['delivered'] if not o['near_landed']]
                impact=offered[-1]['near_contact'] if offered else None
            if impact is None:
                category='no_actual_contact'
            else:
                separation=next((e['time'] for e in row['events'] if e['kind']=='separation' and
                    e.get('collider')=='learner_racket' and e['time']>=impact['time']),None)
                category=('before_contact' if now<impact['time'] else 'within_contact' if separation is not None and now<separation
                    else 'after_separation' if separation is not None else 'unresolved_contact')
                if category=='after_separation':
                    late.append(dict(slot=slot,release=doc['cards'][slot]['id'],issued_tick=note['tick'],
                        paid=item['paid'],delay_after_separation=now-separation))
            counts[('paid_' if item['paid'] else 'missed_')+category]+=1
    return dict(source=_hash(path),games=len(doc['rows']),label_timing=dict(counts),after_separation=late)


def run():
    cpu,wall=process_time(),monotonic()
    doc=_read(PUBLIC);cases=[];potential=[];total=Counter()
    for slot,row in enumerate(doc['rows']):
        decisions=row['forward_observer']['decisions']
        if len(decisions)!=len(row['actions']):
            raise ValueError('Missing actual precommand public input')
        notes={n['tick']:n for n in row['searches']};selected=None;eligible=[]
        for obs in decisions:
            tick,x=obs['tick'],obs['prior']
            if x is not None and x[4]>.9:
                selected=None
            note=notes.get(tick)
            if note and (note.get('chosen') or note.get('prepare')):
                selected=(note,5 if note.get('chosen') else 3,bool(note.get('chosen')))
            if selected is None:
                continue
            note,lease,legal=selected
            age=tick-note['tick']
            deadline=note['tick']+int(np.ceil(note.get('contact_delay_s',0.)*60.))+2
            if legal and lease<=age<21 and tick<=deadline and x is None:
                eligible.append(tick)
        for offer in row['placements']['delivered']:
            begin=offer['far_contact']['step']
            end=(offer.get('near_contact') or row['events'][-1])['step']
            # Event step n belongs to actual command n-1; do not include a
            # search at n after the first physical contact already occurred.
            ticks=[t for t in eligible if begin<=t<end]
            recent=[o for o in decisions[max(begin,end-21):end] if o['prior'] is None]
            if recent:
                total['receives_with_invalid_public_input_in_final21']+=1
            if ticks:
                total['eligible_paid' if offer['near_landed'] else 'eligible_missed']+=1
                total['eligible_controls']+=len(ticks)
                potential.append(dict(slot=slot,release=doc['cards'][slot]['id'],leg=offer['leg'],
                    paid=bool(offer['near_landed']),controls=ticks))
        cases.append(dict(slot=slot,release=doc['cards'][slot]['id'],all_eligible_controls=eligible))
    credit={str(p):credit_scope(p) for p in CREDIT}
    output=dict(sources={str(p):_hash(p) for p in (PUBLIC,*CREDIT,Path(__file__))},
        public_games=len(doc['rows']),public_controls=sum(len(r['actions']) for r in doc['rows']),
        trigger='Onlyanactualmissing/invalidpublicstate(xNone), after5clockexpiryofanearliernominallylegalchoice, beforeitsownpredictedcontactceil+2clocks andwithinthe21clockbuffer. Clearonordinaryoutgoingobservation; interveningpreparedreplacementremoveslegaleligibility. Noheight, actualcontacttime, missingfutureobservationoroutcomedecidestrigger. Nativeeventsthenidentifywhetheritwouldhaveactedbeforephysicalcontact.',
        counts=dict(total),precontact_candidates=potential,cases=cases,reuse_credit_timing=credit,
        cpu_s=process_time()-cpu,wall_s=monotonic()-wall,new_native_controls=0,
        inference='Zeroeligibleprecontactgapsdoesnotproveeveryocclusionharmless. Itfalsifiesthisbufferextensiontriggeronthese32completeordinarytapes; noactorornativetestisjustified. Existingdirectlabelsherealsoarenotpostseparationmiscredits.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(ROOT/'gap-and-credit.json',output)
    print('TT224 gap',dict(total),'candidates',len(potential),'credit',{k:v['label_timing'] for k,v in credit.items()})


if __name__=='__main__':
    run()
