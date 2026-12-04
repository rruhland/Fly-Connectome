"""Action-only independent native/CAD checks of selected autonomous gains."""
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, process_time
import os

from . import tt488_shadow_course as study
from .tt4_transfer_trial import _hash, _read, _write

ROOT = study.ROOT


def main():
    os.sched_setaffinity(0, {0})
    if os.getpriority(os.PRIO_PROCESS, 0) < 5:os.nice(5-os.getpriority(os.PRIO_PROCESS, 0))
    p = _read(study.PLAN)
    ready = _read(study.expert.PLAN)['ready']
    cases = []
    for ident in (9352, 5688):
        j = next(i for i, c in enumerate(p['assessment']) if c['id'] == ident)
        f = ROOT/f'fresh-{j:02d}-final.json.gz'
        d = _read(f)
        cases.append((f, d['points'], False))
    v = next(r for r in p['retention'] if r['card']['id'] == 6497)
    f = ROOT/f"retention-{v['index']:02d}-final.json.gz"
    d = _read(f)
    cases.append((f, [dict(d, card=v['card'], shot=v['shot'])], True))
    # The only strict identical-incoming rescue on the retention panel.
    # Reissue both sides, rather than treating longer changed rallies as this
    # stronger form of evidence.
    v = next(r for r in p['retention'] if r['card']['id'] == 12353)
    for f in (Path(v['baselines']['residual']['path']),
              ROOT/f"retention-{v['index']:02d}-final.json.gz"):
        d = _read(f)
        cases.append((f, [dict(d, card=v['card'], shot=v['shot'])], True))
    wall, cpu = monotonic(), process_time()
    dest = ROOT/'native-gain-witness.json'
    previous = _read(dest) if dest.exists() else dict(rows=[], cpu_s=0., wall_s=0.)
    results = previous['rows']
    for f, points, original in cases:
        saved = next((r for r in results if r['source'] == str(f)), None)
        if saved is not None:
            if saved['source_sha256'] != _hash(f):raise ValueError('Selected tape changed')
            continue
        proofs = []
        for row in points:
            with study.judge.court(ready) as (arena, clearance), (nullcontext() if original else study.opponent.enabled([])):
                proof = study.judge.replay_point(arena, clearance, row, 'TT488_final_selected_verification')
            proofs.append(proof)
        results.append(dict(source=str(f), source_sha256=_hash(f), proofs=proofs,
            legal=sum(x['stats']['near'] for x in proofs), powered=sum(x['stats']['answered'] for x in proofs),
            original_opponent=original, all_clear=all(x['clearance']['clear'] for x in proofs)))
        print('independent reissue', results[-1]['legal'], results[-1]['powered'], results[-1]['all_clear'], flush=True)
    _write(dest, dict(rows=results,
        selected_after_complete_frozen_assessment=True, independent_performance_draw=False,
        no_teacher_or_pupil_in_replay=True,
        cpu_s=previous['cpu_s']+process_time()-cpu,
        wall_s=previous['wall_s']+monotonic()-wall))


if __name__ == '__main__':main()
