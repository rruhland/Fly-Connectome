"""Independent native reissue/CAD of the one gained fresh opening; no new fit."""
from pathlib import Path
from time import monotonic, process_time
import os

from . import tt462_streak_witness as witness
from . import tt463_reactive_repair as opponent
from .tt480_transition_actor import ROOT
from .tt4_transfer_trial import _hash, _read, _write


def main():
    os.sched_setaffinity(0, {0})
    if os.getpriority(os.PRIO_PROCESS, 0) < 5:os.nice(5-os.getpriority(os.PRIO_PROCESS, 0))
    p = _read(ROOT/'native.protocol.json')
    c = next(c for c in p['fresh'] if c['id'] == 10384)
    ready = _read(Path('artifacts/tt476_teacher_capacity/protocol.json'))['ready']
    wall, cpu = monotonic(), process_time()
    rows = []
    for role in ('initial', 'final'):
        path = ROOT/'exam'/f'fresh-10384-{role}.json.gz'
        data = _read(path)
        signed = dict(data['record'], card=c, shot=p['shots'][str(c['id'])])
        with witness.court(ready) as (arena, clearance), opponent.enabled([]):
            proof = witness.replay_point(arena, clearance, signed, role)
        if proof['stats']['near'] != data['summary']['legal']:
            raise ValueError('Independent native referee disagrees')
        rows.append(dict(role=role, source_sha256=_hash(path), proof=proof))
    _write(ROOT/'gain-native-witness.json', dict(
        selected_after_fixed_assessment=True,
        scope='Independent exact-action native reissue of an observed held gain, with native CAD and separate referee. Not a new independent draw, policy test, teaching observation, checkpoint choice or performance sample.',
        rows=rows, cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-wall))
    print([(r['role'], r['proof']['stats']['near'], r['proof']['stats']['answered'], r['proof']['clearance']['clear']) for r in rows], flush=True)


if __name__ == '__main__':main()
