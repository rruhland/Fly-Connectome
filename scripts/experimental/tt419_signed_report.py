"""Assemble full physical score ledgers and observed motion for TT419."""
from collections import Counter

import numpy as np

from . import tt399_central_report as grade, tt419_signed_motor as t
from .tt4_transfer_trial import _hash, _read, _write


def qstats(x):
    return np.quantile(x,[.10,.50,.90]).tolist() if x else None


def report(partial=False):
    p=t.seal(); practice=_read(t.PRACTICE)
    ds=[(r['id'],q) for r in practice['games'] for q in r['cases']]
    body={n:dict(options=0,touches=0,real_changes=0,paired_optical_exit=0,clock3_up=[],clock3_pitch=[],
                 clock5_up=[],clock5_pitch=[],lift_exit=[],departure_vy=[],value=[]) for n in t.NAMES}
    # Pure public camera/calibrated body differences at fixed clocks on paired histories.
    source={r['shot']['id']:r for r in _read(t.ARCHIVE)['rows']}; model=t.board.BodyMap()
    for release,s in ds:
        b=s['branches']
        if not s['incoming_matched']:continue
        sensor=source[release]['tt386']['sensor']
        for r in b:
            m=body[r['option']]
            m['options']+=1
            m['touches']+=bool(r['offer'] and r['offer']['near_contact'])
            m['real_changes']+=bool(r['changed'])
            for i in (3,5):
                if i<len(r.get('actual_motion',[])) and s['tick']+i<len(sensor):
                    tt,q,achieved=r['actual_motion'][i]; old=sensor[s['tick']+i]
                    if tt!=old[0]:raise ValueError('Wrong clock for actual motion comparison')
                    pose=t.pose(model,np.array(old[2]))
                    m[f'clock{i}_up'].append(.001**-1*(achieved[2]-pose[2]))
                    m[f'clock{i}_pitch'].append(float(np.degrees(np.arcsin(achieved[5])-np.arcsin(pose[5]))))
            if r['optical_exit'] and b[0]['optical_exit']:
                m['paired_optical_exit']+=1
                m['lift_exit'].append(r['optical_exit']['velocity'][2]-b[0]['optical_exit']['velocity'][2])
                m['departure_vy'].append(r['optical_exit']['velocity'][1]-b[0]['optical_exit']['velocity'][1])
    motion_fields=('clock3_up','clock3_pitch','clock5_up','clock5_pitch','lift_exit','departure_vy')
    body={k:{g:qstats(v) if g in motion_fields else v for g,v in b.items()} for k,b in body.items()}
    for m in body.values():m.pop('value')
    lead_ms=[1000*(b['offer']['near_contact']['time']-s['tick']*t.DT) for _,s in ds if
             (b:=s['branches'][0])['offer']['near_contact']]
    saved=[]; regressed=[]
    for release,s in ds:
        b=s['branches']
        good=[z['option'] for z in b[1:] if z['paid'] and not b[0]['paid']]
        bad=[z['option'] for z in b[1:] if not z['paid'] and b[0]['paid']]
        if good:saved.append(dict(id=release,leg=s['leg'],options=good))
        if bad:regressed.append(dict(id=release,leg=s['leg'],options=bad))
    tr=dict(archived_full_points=len(practice['games']),genuine_cut_count=len(ds),
            exact=sum(q['incoming_exact'] for _,q in ds),matched=sum(q['incoming_matched'] for _,q in ds),
            no_public_cut=sum(len(r['no_public_cut']) for r in practice['games']),
            any_paid=sum(any(z['paid'] for z in q['branches']) for _,q in ds),
            touched_baseline_fault=sum(not q['branches'][0]['paid'] and bool(q['branches'][0]['offer']['near_contact']) for _,q in ds),
            real_lead_ms=qstats(lead_ms), rescues=saved, regressions=regressed,
            motion_fields='clock up mm/pitch deg, exit m/s; optical pose from actual encoders, flight from standard fitted RGB; p10/50/90',
            motion=body)
    if partial:
        print(tr)
        return tr
    f=t.fit()
    tape_roles={}; ledgers={}
    for role in ('zero','learned','fixed'):
        path=t.ROOT/f'held-{role}.json.gz'; d=t.CENTER.mixed.h.finished(path,t.N_HELD)
        if d['cards']!=p['deck']['assessment'] or d['plan_sha256']!=_hash(t.HELD):
            raise ValueError('TT419 omitted or reassigned a held point')
        r=[grade.tally(v,'central') for v in d['rows']]; ledgers[role]=[q.pop('exact_inputs') for q in r]
        cs=Counter();choices=Counter(); terms=Counter()
        for rr,z in zip(r,d['rows'],strict=True):
            cs.update(rr['counts']); terms[rr['outcome']]+=1
            choices.update(t.NAMES[a['option']] for a in z['tt419']['choices'])
        rr=[z['return_count'][0] for z in r]
        tape_roles[role]=dict(tape=str(path),sha256=_hash(path),games=r,whole_rallies=rr,med=float(np.median(rr)),
                              five=sum(z>=5 for z in rr),ten=sum(z>=10 for z in rr),own_max=max(rr),counts=dict(cs),ends=dict(terms),
                              elected=dict(choices),nonzero_games=sum(z['tt419']['changes']>0 for z in d['rows']),
                              changed_public_controls=sum(z['tt419']['changes'] for z in d['rows']))
    comparisons={}
    for k,r in tape_roles.items():
        if k=='zero':continue
        changes=np.array(r['whole_rallies'])-tape_roles['zero']['whole_rallies']
        rng=np.random.default_rng(41941); bootstrap=np.mean(rng.choice(changes,(10000,len(changes))),axis=1)
        pairs=[]; all_exact=[]
        for c,a,b in zip(p['deck']['assessment'],ledgers['zero'],ledgers[k],strict=True):
            for i in sorted(a.keys()&b.keys()):
                o,z=a[i],b[i]
                all_exact.append(dict(id=c['id'],leg=i[0],arrival=i[1],zero=o['grade'],new=z['grade'],
                                      zero_answer=o['powered_answer'],new_answer=z['powered_answer']))
                if o['grade']!=z['grade'] or o['powered_answer']!=z['powered_answer']:pairs.append(all_exact[-1])
        comparisons[k]=dict(deltas=changes.tolist(),mean_delta=float(np.mean(changes)),bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist(),
                            better=int(np.sum(changes>0)),worse=int(np.sum(changes<0)),same=int(np.sum(changes==0)),
                            total_exact=len(all_exact),exact_openings=sum(s['leg']==0 for s in all_exact),exact_changes=pairs)
    data=dict(protocol=_hash(t.PLAN),policy=_hash(t.FIT),practice_receipt=_hash(t.PRACTICE),training=tr,
              learned={k:f[k] for k in ('paid','answered','win','loss','leave_one_release_out','fixed','fixed_beats_zero')},
              roles=tape_roles,comparisons=comparisons)
    _write(t.ROOT/'results.json',data)
    print({k:(v['counts'].get('paid'),v['counts'].get('actual_far_delivery'),v['med'],v['five'],v['changed_public_controls'])
           for k,v in tape_roles.items()},comparisons)
    return data


if __name__=='__main__':
    from sys import argv
    report(len(argv)>1 and argv[1]=='partial')
