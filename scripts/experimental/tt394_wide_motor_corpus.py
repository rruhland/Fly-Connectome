"""Reobserve all 24 original long-course points for direct joint teaching."""
from contextlib import closing
from pathlib import Path
import numpy as np

from . import tt302_original_stereo_replay as camera, tt371_long_ordinary as course
from . import tt388_direct_transfer as study
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt394_wide_motor_corpus')
SOURCE = Path('artifacts/tt371_long_ordinary/live.json.gz')


def capture():
    ROOT.mkdir(parents=True, exist_ok=True)
    doc = _read(SOURCE)
    ready = doc['ready']
    banned = {c['id'] for deck in (*study.assign()['decks'].values(), study.law.seal()['full_active'])
              for c in deck['assessment']}
    if len(doc['rows']) != 24 or any(c['id'] in banned for c in doc['cards']):
        raise ValueError('Expected the entire previous teacher course, disjoint from both new panels')
    outputs = []
    with (study.law.h.old.base.native.driver.enabled(), camera.stock.centered(ready),
          closing(camera.opponent.arena()) as arena):
        cam, rig, stride, low, high = camera.stock.resources(arena)
        with closing(cam):
            for card, row in zip(doc['cards'], doc['rows'], strict=True):
                path = ROOT / f"{card['id']}.npz"
                if not path.exists():
                    observed = camera.expose(arena, cam, rig, stride, low, high, ready, card, row)
                    positions = [np.full(6, np.nan) if r[1] is None else r[1] for r in observed['public_estimate']]
                    encoders = [q[1:7] for q in observed['encoder_blade']]
                    commands = np.asarray(row['actions'])
                    reference = np.asarray(ready, dtype=float)
                    references = []
                    for command in commands:
                        references.append(reference)
                        reference = np.clip(reference + command * stride, low, high)
                    tmp = path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp, x=positions, q=encoders, ref=references, u=commands,
                                        max_search_error=observed['search_p_max_abs_error_m'],
                                        missing=observed['unavailable_search_outputs'])
                    tmp.replace(path)
                    print(card['id'], len(commands), row['score']['learner'], 'max search disagreement',
                          observed['search_p_max_abs_error_m'], flush=True)
                with np.load(path) as data:
                    if not np.array_equal(data['u'], row['actions']) or len(data['q']) != len(row['actions']):
                        raise ValueError('Saved inputs and original physical command labels differ')
                    outputs.append(dict(id=card['id'], path=str(path), sha256=_hash(path),
                                        near=row['score']['learner'], far=row['score']['opponent'],
                                        max_camera_disagreement=float(data['max_search_error']),
                                        unresolved_camera_clocks=int(data['missing'])))
    _write(ROOT/'corpus.json', dict(source=str(SOURCE), source_sha256=_hash(SOURCE),
                                    optic_sha256=_hash(camera.OPTIC), points=outputs))


if __name__ == '__main__':
    capture()
