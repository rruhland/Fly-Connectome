"""CL874. Reissue actions from positions 8 to 15 in the independent witness deck."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import follow_games as live, precision_return as job


def replay(slot):
    assert slot in range(4, 8)
    check = live.check
    write = live.replay._write

    def check_subset(arm, data, deck, ready):
        assert len(deck['assessment']) == 24
        cards = deck['assessment'][8:16]
        check(arm, data, dict(deck, assessment=cards), ready)

    def save(path, data):
        f = Path(__file__).resolve().relative_to(Path.cwd())
        data['pins'][str(f)] = live.digest(f)
        write(path, data)

    with patch.object(live, 'check', check_subset), patch.object(live.replay, '_write', save):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    replay(int(sys.argv[1]))
