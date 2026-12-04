"""Separate physical checks of first two missed opening shadow suggestions.

Nothing here is fitted or called autonomous. Reproduce prior shadow history,
then actually apply six freshly queried expert commands and resume the pupil.
"""
from pathlib import Path

import numpy as np

from . import tt488_shadow_course as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt258_matched_receives import arrival

ROOT = course.ROOT


def main():
    p = course.check()
    models = {_hash(f): f for f in ROOT.glob('bank-*.npz')}
    selected = []
    for c in p['practice']:
        original = _read(ROOT/f"train-{c['index']:02d}.json.gz")
        if original['summary']['opening'] != 0:
            continue
        far_paid = next((e['time'] for e in original['events']
                         if e['kind'] == 'legal_return' and e['side'] == -1), None)
        if far_paid is None:continue
        q = next((r for r in original['unissued_queries']
                  if r['t']/60 >= far_paid and np.max(abs(np.asarray(r['expert_executable_u'])-r['student_u'])) >= .05), None)
        if q is None:continue
        selected.append((c, original, q))
        if len(selected) == 2:break
    _write(ROOT/'validation-selection.json', dict(
        rule='First2 chronological actual opening misses with a material(>=.05) unissued suggestion after the public far legal landing. No selection by counterfactual outcome.',
        selection=[dict(id=c['id'], t=q['t'], checkpoint_sha256=r['checkpoint_sha256']) for c, r, q in selected],
        excluded_from_fitting=True))
    course.initialize(True)
    result = []
    for c, original, q in selected:
        path = ROOT/f"validation-{c['id']}.json.gz"
        if not path.exists():
            got = course.native(c, p['shots'][str(c['id'])], models[original['checkpoint_sha256']],
                                shadow=True, validate_at=q['t'])
            history = got.pop('unissued_queries')
            for item in history:
                item['executed'] = q['t'] <= item['t'] < q['t']+6
            got['query_history'] = history
            got['summary']['shadow_labels'] = sum(not item['executed'] for item in history)
            got['scope'] = 'Separate actually assisted6-control validation; no row enters fitting.'
            _write(path, got)
        got = _read(path)
        t = q['t']
        prefix = got['actions'][:t] == original['actions'][:t]
        matches_label = got['actions'][t] == q['expert_executable_u']
        lhs, rhs = (r['placements']['delivered'][0] for r in (original, got))
        same = arrival(original['events'], lhs) == arrival(got['events'], rhs)
        result.append(dict(id=c['id'], original=original['summary'], patched=got['summary'],
            exact_prepatch_commands=prefix, first_issued_command_matches_original_shadow=matches_label,
            same_actual_first_incoming=same, expert_window_start=t,
            fitting_use=False, autonomous=False))
        print('shadow physical check', c['id'], prefix, matches_label, same,
              original['summary']['legal'], got['summary']['legal'], flush=True)
    _write(ROOT/'validation-results.json', dict(rows=result, actual_interventions=len(result),
        no_fitted_labels=True, no_new_independent_performance_draws=True))


if __name__ == '__main__':main()
