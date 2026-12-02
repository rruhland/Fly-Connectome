
from scripts.experimental import tt263_reactive_opponent as old
from scripts.experimental import tt273_cell_opponent as route
from scripts.experimental.tt273_cell_commission import OUT
from scripts.experimental.tt4_transfer_trial import _read


def test_target_portfolio_preserves_original_fallback_and_depth_bins():
    card = dict(seed=731, reply_seed=173, atlas_stratum='new_depth')
    p = route.portfolio(card,0)
    assert len(p) == route.SIZE + len(old.SECTORS)
    assert len({tuple(r['cell']) for r in p[:route.SIZE]}) == route.SIZE
    assert all(route.cell(r['target'][:3]) == tuple(r['cell']) for r in p[:route.SIZE])
    assert [r['target'] for r in p[route.SIZE:]] == [r['target'] for r in old.portfolio(card,0)]
    assert route.cell([-.21,-1.04,1.09])[:2] == route.cell([-.21,-1.54,1.09])[:2]
    assert route.cell([-.21,-1.04,1.09])[2] != route.cell([-.21,-1.54,1.09])[2]


def test_exact_candidate_proof_from_native_trajectory_stays_inside_actual_depth_shell():
    data = _read(OUT); incumbent, atlas = data['summary']['legal_openings']
    assert (incumbent, atlas) == (12, 12)
    assert data['summary']['actual_new_shell_cells'] == 5
    qualified = [q for r in data['rows'] for q in r['observations'] if q.get('exact_selected_cell')]
    assert len(qualified) == 5
    for q in qualified:
        proof = q['exact_selected_cell']
        assert route.cell(proof['state'][1:4]) == tuple(q['selected']['cell'])
        assert proof['radius_m'] <= .030 and proof['inward_mps'] >= .55
        assert q['exact_same_witness'] is not None
    assert max(len(r['observations'][0]['requested_portfolio']) for r in data['rows']) == 8
