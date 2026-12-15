from scripts.continual import view_offset_score as s
import numpy as np


def test_offset_uses_only_chosen_earlier_impact():
    g = s._read(s.ROOT/'results.json')
    bank = s._read(s.prior.ROOT/'results.json')['prior']
    for name,v in g['cases'].items():
        h = v['history']['align']
        traces = {(a,i,c['policy']):s._read(s.prior.job.folder(a,c['policy'])/f'fixed-{i:02}.json.gz')
                  for (a,i),c in zip(s.prior.ORDER,h)}
        keys = [c['key'] for c in h]
        assert h==s.play('align',keys,bank,traces)
        traces[0,0,h[0]['policy']]['impulse']['updates'] = []
        for a,i in s.prior.ORDER:
            for role in ('reset','positive','negative'):
                if (a,i,role) not in traces:
                    traces[a,i,role] = s._read(s.prior.job.folder(a,role)/f'fixed-{i:02}.json.gz')
        changed = s.play('align',keys,bank,traces)
        assert h[0]['policy']==changed[0]['policy']
        assert changed[1]['before']==0.
        if name in ('forward','back'):
            assert changed[1]['policy']!=h[1]['policy']


def test_current_optics_and_revisit():
    g = s._read(s.ROOT/'results.json')
    assert all(s.digest(k)==h for k,h in g['pins'].items())
    for slot in range(4):
        meta = s._read(s.ROOT/f'views-{slot}.json')
        assert all(s.digest(k)==h for k,h in meta['pins'].items())
        with np.load(s.ROOT/f'views-{slot}.npz') as z:
            for i,rgb in enumerate(z['rgb']):
                for name,index in s.SCHEDULES.items():
                    assert s.prior.key(rgb[index[i]])==g['cases'][name]['history']['align'][4*i+slot]['key']
    for v in g['cases'].values():
        h = v['history']
        assert {k:s.panel(y) for k,y in h.items()}==v['stats']
        assert {k:s.contrast(h['align'],h[k]) for k in s.ROLES[1:]}==v['contrasts']
    assert g['cases']['back']['passed'] and not g['passed']
