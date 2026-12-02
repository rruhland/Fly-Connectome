from contextlib import closing

import numpy as np

from scripts.experimental.tt289_wide_runtime import balanced_source, continuation, opponent, stable, two_worker_impact


def test_two_independent_native_far_impact_workers_return_exact_stock_rows():
    rng = np.random.default_rng(289)
    n = 85
    state = np.zeros((n,10))
    state[:,1:4] = rng.uniform([-.4,.65,.90],[.4,1.55,1.20],size=(n,3))
    state[:,4:10] = rng.uniform([-.5,2.,-.75,-35.,-10.,-10.],[.5,4.,1.,35.,10.,10.],size=(n,6))
    nrm = rng.uniform([-.2,-1.2,-.4],[.2,-.8,.45],size=(n,3))
    nrm /= np.linalg.norm(nrm,axis=1,keepdims=True)
    drive = rng.uniform([-.2,-2.,.4],[.2,-.6,1.2],size=(n,3))
    with closing(opponent.arena()) as a:
        one = a.partner.impact.solve(state,nrm,drive)
        with two_worker_impact():
            two = a.partner.impact.solve(state,nrm,drive)
    assert all(x.tobytes() == y.tobytes() for x,y in zip(one,two,strict=True))


def test_stable_hash_removes_only_timing_not_a_command_or_signed_zero():
    keys = ('actions','events','placements','score','searches','planner','memory','motor_audit')
    a = {k: {} for k in keys}
    a['actions'] = [[1.,-0.]]
    b = dict(a, planner={'search_cpu_s': 15.})
    assert stable(a) == stable(b)
    b['actions'] = [[1.,0.]]
    assert stable(a) != stable(b)


def test_balanced_native_patch_only_changes_the_two_dispatch_lines():
    stock = continuation.CPP.read_text().splitlines()
    alternative = balanced_source('\n'.join(stock)).splitlines()
    changed = [(a,b) for a,b in zip(stock,alternative,strict=True) if a!=b]
    assert changed == [
        ('    #pragma omp parallel num_threads(2)', '    #pragma omp parallel num_threads(2) if(count > 1)'),
        ('        #pragma omp for schedule(dynamic, 8)', '        #pragma omp for schedule(dynamic, 1)'),
    ]
