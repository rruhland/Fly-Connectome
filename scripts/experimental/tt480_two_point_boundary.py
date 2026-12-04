"""Honor the parent's resource amendment at a completed point boundary only.

The already running worker has four points in memory. Its existing between-point
budget guard rereads the protocol. After BOTH unchanged first-block points have
complete receipts, temporarily lower that guard to stop before point3. The
scheduled first-block model update runs before that guard. No score is examined.
"""
from pathlib import Path
from time import monotonic, sleep

from .tt4_transfer_trial import _hash, _read, _write


def main():
    root = Path('artifacts/tt480_transition_actor')
    started = monotonic()
    while monotonic()-started < 2400:
        paths = [root/'practice'/f'0-{j}.json.gz' for j in range(2)]
        try:
            data = [_read(p) for p in paths]
        except (FileNotFoundError, EOFError, ValueError, OSError):
            sleep(.5)
            continue
        if [d['id'] for d in data] != [6608, 5584] or any(d['summary']['terminal'] is None for d in data):
            raise ValueError('Wrong/incomplete unchanged actual points')
        protocol = root/'native.protocol.json'
        previous = _read(protocol)
        (root/'native.protocol-v2.json').write_bytes(protocol.read_bytes())
        runner = Path('scripts/experimental/tt480_coaching_course.py')
        (root/'executed-native-v2.py').write_bytes(runner.read_bytes())
        previous['maximum_campaign_cpu_s'] = 0
        previous['operational_stop'] = 'Parent explicitly amended to first2 unchanged full coached points and first block endpoint, before any practice outcome. Temporary existing guard stops the old in-memory4-point worker only after its first block update. No score-dependent choice.'
        _write(protocol, previous)
        _write(root/'two-point-boundary.json', dict(
            mechanism='Existing worker between-point guard only; no active native point interrupted.',
            receipts={str(p): _hash(p) for p in paths}, original_protocol_sha256=_hash(root/'native.protocol-v2.json'),
            interim_protocol_sha256=_hash(protocol), score_read_for_selection=False,
            preserved_cases=[6608, 5584], endpoint='block-1.npz',
            required_frozen_followup='all8 fresh and4 retention, independent of scores',
            watcher_wall_s=monotonic()-started))
        print('Applied parent2-point boundary after two complete receipts; no score selection', flush=True)
        return
    raise TimeoutError('No complete two-point receipts; active worker left unchanged')


if __name__ == '__main__':main()
