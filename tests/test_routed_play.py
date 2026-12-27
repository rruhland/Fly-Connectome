"""CL1709-16. Physical changes, motion evidence, controller output and transfer."""
import copy
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import plant_switch as plant,delay_readout as cue
from scripts.continual import routed_play_score as score, recorded_reentry as real
from scripts.continual import delay_readout_groups as groups,remaining_motion_score as hold


def load(f):
    raw = f.read_bytes()
    return json.loads(gzip.decompress(raw) if f.suffix=='.gz' else raw)


def test_known_sources():
    for f in [plant.ROOT/'results.json',cue.ROOT/'fit.json',cue.ROOT/'results.json.gz',
              cue.ROOT/'groups.json',score.ROOT/'results.json',score.ROOT/'restoration.json',
              hold.ROOT/'results.json.gz',real.ROOT/'results.json.gz']:
        digest = load(f)['pins']
        assert plant.src.pins(list(map(Path,digest)))==digest


def test_static_and_dynamic():
    for g in range(4):
        curves = np.asarray(plant.curves(g))
        assert curves.shape==(2,3,9)
        np.testing.assert_array_equal(curves[:,:,-1],1.)
        assert curves[g//2,:,:2].mean()<curves[1-g//2,:,:2].mean()
        assert all({plant.level(g,k),plant.level(g,k+1)}=={.62,.78} for k in (0,2,4))
        assert plant.level(g,8) is None


def test_switch_guard_and_index():
    command = """
    const curves=JSON.parse(process.argv[1]);
    require('./scripts/continual/plant_switch.cjs').install(curves);
    const {Plant}=require('./scripts/continual/lag_probe.cjs');
    const p=new Plant(curves[0],'curve',false);
    for(let t=0;t<600;t++){
      p.advance([1,1,1]);
      if(p.response!==curves[Number(t>=301&&t<591)])throw Error("timing");
    }
    const b=new Plant(curves[0],'curve',false);
    for(let t=0;t<301;t++)b.advance([t,0,0]);
    try{b.advance([0,0,0]);process.exit(1);}
    catch(e){if(!e.message.includes("Unsettled"))throw e;}
    """
    subprocess.run(['node','-e',command,json.dumps(plant.curves(0))],check=True)


def test_stationary_and_translation():
    m = cue.acquire.learned()
    u = np.zeros((60,3))
    q = np.zeros_like(u)
    assert cue.cue(u,q,m)==0.
    u[2:] = 5
    q[3:] = 4
    v = cue.cue(u,q,m)
    assert v!=0 and cue.cue(u+5,q-7,m)==pytest.approx(v)


def test_delay_group_omissions():
    data = load(cue.ROOT/'results.json.gz')
    audit = groups.compare(data['data']['switch'])
    assert audit==load(cue.ROOT/'groups.json')['audit']
    assert audit['omit']==[-1,-4,0,2] and audit['identified']==93
    assert all(r['correct'] for r in audit['gains'])


def test_active_read_always_precedes_effect():
    rows = score.read(score.sim.path(1,'route'))[:2]
    original = list(score.history(rows,'route'))
    altered = copy.deepcopy(rows)
    active = [t for t in altered[1]['trace'] if t['started']]
    active[2]['encoder'][0] += .3
    after = list(score.history(altered,'route'))
    assert original[0]==after[0]
    assert original[1]['signals'][:2]==after[1]['signals'][:2]
    assert original[1]['signals'][2]!=after[1]['signals'][2]


def test_held_and_returning():
    for g in range(4):
        ready = load(score.ROOT/f'check-{g}.json')
        for k,v in ready['proof'].items():
            assert v['reissued']==525 and v['actuator']==1016
            chosen = [r['selected'] for r in v['assignments']]
            assert chosen==[0,0,1,1,2 if k=='recent' else 0,2 if k=='recent' else 0,None]
        for r in ready['rows']:
            assert (r['route']['hits'],r['route']['high'])==(r['recent']['hits'],r['recent']['high'])
            if r['offer']==8:
                assert not any(r[k]['active'] for k in ('prior','reset','fixed',*score.MODES))
    pairs = load(score.ROOT/'restoration.json')['rows']
    assert len(pairs)==8 and all(r['lead_ms']>0 and r['peak_counts']>0 for r in pairs)


def test_hardware_reentry():
    d = load(real.ROOT/'results.json.gz')
    rows = [r for r in d['records'] if r['kind']=='desk']
    assert [int(r['key']) for r in rows]==list(range(41,59))
    assert d['reference']==pytest.approx(.06946483170846658,abs=1.e-10)
    for r in rows:
        if r['group'] and not r['index']:
            assert np.mean(r['errors']['full'])<np.mean(r['errors']['masked'])
    for key in ('table','bounce','desk'):
        v = d['summary'][key]['all']
        assert v['pooled'][2]>v['full'][2]>v['own'][2]
