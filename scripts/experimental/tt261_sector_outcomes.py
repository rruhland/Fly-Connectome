"""Audit second-search physical support separately from request accuracy."""

from collections import Counter

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from . import tt261_sector_commission as original
from . import tt261_sector_opponent as gates
from . import tt261_sector_refinement as refinement

OUT = gates.ROOT / 'refinement-check.json'


def accepted(row):
    return row['trace'][0] if row['trace'] else None


def key(row):
    return row['card']['key']


def main():
    old = _read(original.OUTPUT)['rows']
    d = _read(refinement.EVIDENCE)
    assert d['plan'] == _hash(refinement.PROTOCOL)
    bounds = gates.atlas()
    groups = {}
    for label, source, changed in (('reissued',old,d['sets']['old_refined']),
                                   ('fresh',d['sets']['fresh_primary'],d['sets']['fresh_refined'])):
        source = {key(r):r for r in source}
        outcomes, edge = {}, []
        for r in changed:
            baseline = source[key(r)]
            before, after = accepted(baseline), accepted(r)
            s = r['sector']
            result = outcomes.setdefault(s, Counter())
            target = r['placements']['requested'][0]['target']
            assert target == baseline['placements']['requested'][0]['target']
            result['assigned'] += 1
            result['before_legal'] += before is not None
            result['before_exact_contract'] += bool(before and before['supported'])
            result['after_legal'] += after is not None
            result['after_exact_contract'] += bool(after and after['supported'])
            result['legal_retained'] += before is not None and after is not None
            result['prior_legal_event_tape_identical'] += before is not None and baseline['events']==r['events']
            result['eligible_own_incoming'] += any(e['kind']=='legal_return' and e['side']==1 for e in r['events'])
            if after:
                same = (bounds.screen(after['search_path'],s,timing=True,witness_index=after['planned']['support_index'])
                        if after['planned'] else None)
                result['after_same_patch_without_aim_gate'] += same is not None
                if same is not None and after['supported'] is None:
                    error = abs(np.asarray(same['state'][1:4])-target[:3])
                    edge.append(dict(release=r['card']['id'], sector=s, request=target,
                                     actual_same_patch=same, abs_xyz_error_m=error.tolist(),
                                     xyz_threshold_excess_m=np.maximum(0,error-gates.TARGET_MARGIN).tolist(),
                                     bounce_error_m=after['bounce_error_m']))
        groups[label] = dict(sectors={s:dict(c) for s,c in outcomes.items()}, edge=edge)
    report = dict(baseline_sha256=_hash(original.OUTPUT), refined_sha256=_hash(refinement.EVIDENCE), groups=groups)
    _write(OUT,report)


if __name__ == '__main__':
    main()
