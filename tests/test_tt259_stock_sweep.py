from contextlib import closing

import numpy as np

from scripts.experimental import tt259_stock_sweep as sample
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_ready_repeat_checks_every_substep_and_keeps_stock_tool():
    source = _read(sample.ATLAS)
    ready = np.asarray(source['ready'])
    with sample.centered(ready), closing(sample.arena(width=32,height=24)) as main:
        check = sample.StockSweep(main, main, ready)
        cmd = dict(id=-1, family='ready', goal=ready[:5].tolist())
        result = check.measure(cmd)
        assert not result['fault']
        assert result['checked_native_substeps'] == round(max(sample.LEADS) / main.model.opt.timestep)
        assert len(result['attained']) == len(sample.LEADS)
        assert result == check.measure(cmd, result['controls'])
        for node in result['attained']:
            assert node['clearance_lower_bound_m'] >= sample.CAD_MARGIN
            assert min(-sample.APPROACH_VECTORS[node['ingress_vectors']] @ node['normal']) >= sample.NORMAL_SPEED


def test_fixed_atlas_and_independently_attained_positive_support():
    out = _read(sample.ROOT/'summary.json')
    assert out['atlas_sha256'] == _hash(sample.ATLAS)
    assert out['program_paths_sha256'] == _hash(sample.ROOT/'native-routes.json.gz')
    assert len(out['replay_checked_programs']) == 4
    assert out['count'] == sample.SAMPLES + 1
    stat = out['stats']['common_corridor']
    assert stat['common_cells'] < stat['atlas_cells'] < stat['native_cells']
    assert stat['only_native_cells']
    assert out['witnesses']['high']['independent_programs_at_least_25mm_past_atlas_patch'] > 50
    for k in ('left','right','low','high'):
        assert out['witnesses'][k]['excess_over_any_atlas_patch_m'] > .04
