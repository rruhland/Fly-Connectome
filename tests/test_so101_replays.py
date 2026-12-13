from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.experimental.so101_replay_films import CLIPS, OUT


@pytest.mark.parametrize("name", CLIPS)
def test_archived_sources_and_encoded_replays(name):
    receipt = json.loads((OUT/f'{name}.json').read_text())
    assert sha256((OUT/f'{name}.mp4').read_bytes()).hexdigest() == receipt['sha256']
    captures = receipt['captures']
    assert list(captures) == CLIPS[name]
    assert receipt['fps'] == 30
    for part in captures.values():
        assert sha256(Path(part['source']).read_bytes()).hexdigest() == part['sha256']
    if name == 'adaptation':
        assert [p['count'] for p in captures.values()] == [35,9,38,26]
        parts = [p for k,p in captures.items() if k.endswith('-table')]
    else:
        parts = list(captures.values())
    assert sum((p['commands']+1)//2+24 for p in parts) == receipt['frames']
    if name == 'transfer':
        assert parts[0]['shared_checkpoint'] == parts[1]['shared_checkpoint']
        assert [p['count'] for p in parts] == [12,31]
    if name not in ('standard','rapid'):
        assert all(p['rgb_checked'] for p in captures.values())
