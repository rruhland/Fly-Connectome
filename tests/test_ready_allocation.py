"""Constrained Ready target, independent scoring and comparison to archived geometry."""
import gzip
import json
import subprocess

import numpy as np

from scripts.continual import ready_allocation_score as audit
from scripts.continual.ready_allocation import ROOT, SCRIPT


def test_prepare_exact_integer_optimum():
    rng = np.random.default_rng(1563)
    cases = []
    answers = []
    for _ in range(100):
        before = np.r_[0, rng.integers(-34, 35, size=3), 0]
        base = np.r_[0, np.clip(rng.integers(-18, 19), before[1:4]-30, before[1:4]+30), 0]
        response = rng.uniform(.03, 1.2, 3)
        args = [(base*audit.STEP).tolist(), (before*audit.STEP).tolist(), response.tolist()]
        cases.append(args)
        answers.append(audit.optimum(*args))
    js = """const {allocate}=require(process.argv[1]);
    const data=JSON.parse(require('node:fs').readFileSync(0));
    console.log(JSON.stringify(data.map(a=>allocate(...a))));"""
    records = json.loads(subprocess.check_output(['node', '-e', js, SCRIPT],
                                                 input=json.dumps(cases), text=True))
    assert records == answers
    for record, (base, before, _) in zip(records, cases, strict=True):
        assert sum(record) == sum(base)
        assert max(map(abs, record)) <= 18*audit.STEP
        assert max(abs(np.subtract(record, before))) <= 30*audit.STEP


def test_changed_response_reassigns_travel_and_preserves_sum():
    base = (np.array([0, -14, -14, -14, 0])*audit.STEP).tolist()
    target = audit.optimum(base, base, [.15, .65, .37])
    inverse = audit.optimum(base, base, [.65, .15, .37])
    np.testing.assert_array_equal(np.array(target)/audit.STEP, [0, -18, -6, -18, 0])
    np.testing.assert_array_equal(np.array(inverse)/audit.STEP, [0, -6, -18, -18, 0])


def test_inclination_matches_recorded_normal_before_motion():
    rows = json.loads((ROOT/'results.json').read_bytes())['rows']
    for g in audit.GROUPS:
        source = ROOT.parent/f'cl1557_flight_exchange/part-{g}.json.gz'
        data = json.loads(gzip.decompress(source.read_bytes()))['rows']
        for r in data:
            if r['history'] == audit.PANEL and r['player'] == 'zero':
                saved = next(s['zero'] for s in rows if s['seed'] == r['seed'])
                angle = np.rad2deg(np.arccos(r['params'][123]))
                np.testing.assert_allclose(saved['geometry']['inclination_deg'], angle, rtol=0, atol=1e-9)
