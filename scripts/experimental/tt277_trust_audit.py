"""Independently replay the observed TT277 motor tapes and grade physical change."""

from pathlib import Path
from unittest.mock import patch

from . import tt37_joint_report as clear, tt274_direct_rate_search as prior
from . import tt277_innovation_echo as echo, tt277_signed_echo as stereo
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def audit():
    book = _read(stereo.ROOT / 'native-results.json')
    zero = prior.ROOT / 'zero.json.gz'
    src = _read(zero)['rows'][0]
    labels = [r['label'] for r in book['training']]
    paths = [zero, *(stereo.ROOT / (label + '.json.gz') for label in labels)]
    results = []
    with patch.object(clear, 'arena', prior.base.opponent.arena):
        for p in paths:
            d = _read(p)
            row = d['rows'][0]
            a, b = src['placements']['delivered'], row['placements']['delivered']
            assert a[0] == b[0]
            assert prior.signature(a[1]) == prior.signature(b[1])
            assert row['actions'][:159] == src['actions'][:159]
            safe = clear.replay_case(d['ready'], 'random', d['cards'][0], row)
            assert safe['event_sha256'] == digest_json(row['events'])
            assert not safe['clearance']['penetration_samples']
            played = stereo.replay(p)
            opt = echo.observe(played)
            if p != zero:
                _write(stereo.ROOT / (p.name.removesuffix('.json.gz') + '-public.json.gz'), played)
            start = b[1]['near_contact']['time']
            end = [e for e in row['events'] if e['time'] >= start]
            struck = next(e for e in end if e.get('collider') == 'learner_racket')
            bounce = next((e for e in end if e['kind'] == 'legal_return' and e['side'] == 1), None)
            replied = [e for e in end if e['kind'] == 'contact' and e.get('side') == -1]
            far = [r for r in row['tt243']['far_plan'] if r['reception'] == 2]
            rr = dict(label=p.name, source_sha256=_hash(p), reference_prefix_ticks=159,
                      arrival_sha256=prior.signature(b[1]), earlier_paid=b[0]['near_landed'],
                      own=row['score']['learner'], far=row['score']['opponent'], proof=safe,
                      release_echo_public=opt, terminal_event=end[-1],
                      native_outbound=struck['velocity'],
                      native_legal_landing=None if bounce is None else bounce['location'],
                      subsequent_actual_far_contacts=len(replied),
                      far_evaluation_windows=[{k: r.get(k) for k in (
                          'stage', 'time_s', 'windows', 'verified', 'qualified_candidates', 'selected_index')}
                                              for r in far])
            results.append(rr)
            print(p.name, rr['native_legal_landing'], rr['subsequent_actual_far_contacts'],
                  safe['clearance']['samples'], opt['kind'], opt.get('outbound'), flush=True)
    _write(stereo.ROOT / 'physical-proof.json', dict(source_sha256=_hash(Path(__file__)), rows=results))


if __name__ == '__main__':
    audit()
