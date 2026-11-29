"""Recompute memory-transfer scores, first/shared arrivals, custody and costs."""
from pathlib import Path

from . import tt183_wrist_transfer as trial
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent import draw


def metrics(rows):
    offers=[r['placements']['delivered'] for r in rows]
    first=[group[0] for group in offers if group]
    later=[v for group in offers for v in group[1:]]
    return dict(assigned_games=len(rows),own_returns=sum(r['score']['learner'] for r in rows),
        zero_return_games=sum(r['score']['learner']==0 for r in rows),
        first_actual_returns=sum(bool(v['near_landed']) for v in first),first_actual_opportunities=len(first),
        later_actual_returns=sum(bool(v['near_landed']) for v in later),later_actual_opportunities=len(later),
        natural_points=sum(r['events'][-1]['kind']=='point' for r in rows),
        capped_points=sum(r['events'][-1]['kind']!='point' for r in rows),
        maximum_point_returns=max([r['score']['learner'] for r in rows],default=0))


def shared(left,right):
    left={v['leg']:v for v in left['placements']['delivered']}
    right={v['leg']:v for v in right['placements']['delivered']}
    matches=[];unmatched=[]
    for leg in sorted(left.keys()&right.keys()):
        equality={k:digest_json(left[leg][k])==digest_json(right[leg][k])
            for k in ('far_contact','near_bounce','receive_line')}
        if all(equality.values()):
            matches.append(dict(leg=leg,left_paid=bool(left[leg]['near_landed']),right_paid=bool(right[leg]['near_landed'])))
        else:unmatched.append(dict(leg=leg,equality=equality))
    return dict(exact_shared_arrivals=len(matches),matches=matches,unmatched=unmatched,
        right_only_paid_on_exact_shared=sum(not r['left_paid'] and r['right_paid'] for r in matches),
        left_only_paid_on_exact_shared=sum(r['left_paid'] and not r['right_paid'] for r in matches),
        scope='Exact native far hit, table bounce and upstream receive line, including event time. Later matches may follow different earlier arm recovery states; these are shared incoming balls, not cloned full policy histories. Nonmatching later trajectory branches are retained and not called independent rescues.')


def report():
    plan=_read(trial.PLAN);data=_read(trial.OUT);old=_read(trial.HISTORY)
    if not data['complete']:raise ValueError('Transfer assessment incomplete; do not qualify')
    if data['protocol_sha256']!=_hash(trial.PLAN):raise ValueError('Changed transfer protocol')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed frozen transfer source')
    if not all(data['parity']['checks'].values()):raise ValueError('Original exterior-only stock parity failed')
    expected_slots=plan['blocks'][0]+(plan['blocks'][1] if data['block1_gate']['advance'] else [])
    if [r['slot'] for r in data['rows']]!=expected_slots:raise ValueError('Missing or selected assigned draw')
    original=[];stereo=[];fused=[];cases=[];nominations={k:0 for k in ('stereo','fused')}
    body=data['parity']['proof']['stock_body']
    for item in data['rows']:
        slot=item['slot'];reference=old['rows'][slot];card=old['cards'][slot]
        original.append(reference)
        for mode,record in item['arms'].items():
            row=record['row'];meta=plan['banks'][mode]
            if record['source_bank_serial']!=72 or record['actual_actor_serial']!=73+slot:
                raise ValueError('Actual source/evaluation motor serial changed')
            if not record['exact_loaded_rows'] or record['source_bank_sha256']!=meta['sha256']:
                raise ValueError('Source checkpoint migration changed')
            if row['memory']['before']!=meta['digest'] or row['memory']['after']!=meta['digest']:
                raise ValueError('Acquired motor weights were not frozen')
            if record['stock_body']!=body or not record['source_modules_absent'] or record['view_calls'].get('forbidden_wrist',0):
                raise ValueError('A source fixture/sensor entered original-hardware test')
            if record['view_calls']['exterior_stereo']!=(len(row['actions'])+1)//2:
                raise ValueError('Changed actual standard observation schedule')
            if audit(row['events'],opening_side=1)!=row['score']:
                raise ValueError('Actual native payment tally changed')
            if any(req['target']!=list(draw(card,j,'random',None)[0]) or req['draw']!='random'
                   for j,req in enumerate(row['placements']['requested'])):
                raise ValueError('Original full continuous opponent law changed')
            nominations[mode]+=record['source24_nominees']
        s,f=[item['arms'][mode]['row'] for mode in ('stereo','fused')]
        stereo.append(s);fused.append(f)
        def divergence(a,b):
            return next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
        cases.append(dict(slot=slot,release=card['id'],
            own_returns=dict(original=reference['score']['learner'],stereo_practice=s['score']['learner'],wrist_practice=f['score']['learner']),
            first_changed_control=dict(stereo_vs_original=divergence(reference,s),wrist_vs_original=divergence(reference,f),wrist_vs_stereo=divergence(s,f)),
            opening_match_to_original={mode:record['opening_match_to_original'] for mode,record in item['arms'].items()},
            original_vs_stereo=shared(reference,s),original_vs_wrist=shared(reference,f),stereo_vs_wrist=shared(s,f),
            source24_nominations={mode:record['source24_nominees'] for mode,record in item['arms'].items()}))
    blocks=[]
    for block_index,slots in enumerate(plan['blocks']):
        selected=[i for i,r in enumerate(data['rows']) if r['slot'] in slots]
        if not selected:continue
        blocks.append(dict(index=block_index,slots=slots,metrics={name:metrics([rows[i] for i in selected])
            for name,rows in [('original',original),('stereo_practice',stereo),('wrist_practice',fused)]}))
    first=blocks[0]['metrics']
    gate=(first['wrist_practice']['own_returns']>max(first['original']['own_returns'],first['stereo_practice']['own_returns'])
          and first['wrist_practice']['zero_return_games']<=first['stereo_practice']['zero_return_games'])
    if gate!=data['block1_gate']['advance']:raise ValueError('Predeclared qualification gate arithmetic changed')
    totals={name:metrics(rows) for name,rows in [('original',original),('stereo_practice',stereo),('wrist_practice',fused)]}
    result=dict(schema='tt183_memory_transfer_final_v1',protocol_sha256=_hash(trial.PLAN),receipt_sha256=_hash(trial.OUT),
        original_exterior_only_parity=data['parity']['checks'],
        source_banks=plan['banks'],source_code_and_home_preflight=_read(trial.ROOT/'migration-preflight.json'),
        exclusion_scope='All actual24 source practice IDs and prior physical wrist fitting/scout/CARRY/motor fitting IDs excluded; all32 original historical TT75 draws survived. First8 and next8 used without score selection. Historical outcomes were public before test, never used to fit these final source banks.',
        blocks=blocks,block1_gate=data['block1_gate'],totals=totals,cases=cases,
        actual_controls=data['actual_controls'],cpu_seconds=data['cpu_seconds'],wall_seconds=data['wall_seconds'],
        source24_nomination_totals=nominations,
        stock_body=body,live_wrist_render_or_pose_calls=0,
        qualification='Source training: actual24 carried games per mode on same open-bracket fixture, final checkpoints only,188stereo/187wrist practice returns. Evaluation: original stock body, external-only30Hz images/60Hz commands, standard controller/optical readout and uniform physical opponent, unchanged cap240. Only768 actual earned motor memory rows migrate; weights frozen during test, source serial72 preserved. No source body, sensor fit, readout, fusion code, new training or fitted feature transform enters current policy.',
        limits='Whole-point return totals after action divergence describe each continuous policy branch, not independent same-offer rescues. First/shared-arrival comparisons are reported separately. One source training cohort and at most16 historical test draws do not establish95% receiving reliability or general wrist benefit. New source memories may forget older opening skills; report zeros and first opportunities alongside totals.')
    _write(trial.ROOT/'summary.json',result)
    print({name:r['own_returns'] for name,r in totals.items()})
    print('blocks',[(r['index'],{k:v['own_returns'] for k,v in r['metrics'].items()}) for r in blocks])


if __name__=='__main__':report()
