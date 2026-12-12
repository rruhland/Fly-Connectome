import numpy as np
from scripts.experimental import tt748_rolling_calibration as K
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_native_witness_matches_longest_fixed_game():
    root = K.G.ROOT
    result = _read(root/'summary.json')['result']
    i = int(np.argmax(result['scores']))
    raw = root/f'rolling-{i:02}.json.gz'
    game = _read(raw)
    w = _read(root/f'witness-{i:02}.json.gz')
    assert w['source']==_hash(raw)==result['files'][i]
    assert game['protocol']==w['protocol']==_hash(K.G.PLAN)
    assert game['role']=='rolling' and game['complete']
    assert game['returns']==w['returns']==76
    assert sum(len(p['actions']) for p in game['points'])==w['controls']==7395
    assert len(w['points'])==1
    proof = w['points'][0]
    assert proof['stats']['near']==proof['stats']['answered']==76
    assert proof['clearance']['clear'] and not proof['clearance']['penetration_samples']
    assert proof['clearance']['native_steps_and_final']==59155
    assert game['points'][-1]['reason']=='arm_fault'


def test_all_actual_offers_and_bookkeeping_agree():
    src = _read(K.ROOT/'summary.json')
    result = _read(K.G.ROOT/'summary.json')['result']
    assert src['protocol']==_hash(K.PLAN)
    entries = list(K.collect())
    assert len(entries)==result['total']+24==393
    assert [list(v[1]) for v in entries]==src['keys']
    assert [v[2] for v in entries]==src['actual']
    assert sum(v[3] for v in entries)==24
    ok = np.array(src['actual'],bool)
    assert K.confusion(ok,np.array(src['grades'])[:,1].astype(bool))==src['stats']['all']
    assert K.exposure(np.array(src['distance']),ok)==src['stats']['cohorts']['rolling']
