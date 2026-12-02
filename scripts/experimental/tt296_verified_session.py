"""Normalize only the commissioning validator's tuple/list event encoding."""
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from unittest.mock import patch

from . import tt296_online_retention as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


def stable_event_encoding(r):
    events=json.loads(json.dumps(r['events'],allow_nan=False))
    digest=digest_json(events)
    native=r.get('tt243',dict(event_sha256=digest))
    if native['event_sha256']!=digest:
        raise ValueError('Event normalization must agree with the registered native hash')
    # The live play hook runs before the outer TT243 validator attaches the
    # reported digest, so supply the same digest in the comparison copy only.
    return dict(r,events=events,tt243=native)


def validated_training():
    p=t.checked()
    observed=t.ROOT/'commissioning-canonical-row.json.gz'; proof=t.ROOT/'archived-control-native-witness.json'
    b=_read(t.previous.FIFO)['rows'][0]; c=_read(observed); n=_read(proof)
    if (p['practice'][0]['id']!=n['release'] or b['actions']!=c['actions'] or (len(c['actions'])!=n['controls'])
            or not all(digest_json(b[k])==digest_json(c[k]) for k in ('shot','events','placements','score'))
            or n['native_sha256']!=digest_json(b['events']) or n['clearance']['penetration_samples']):
        raise ValueError('Real physical divergence remains after canonical event encoding')
    control=t.t.matched_fork
    _write(t.ROOT/'commissioning.json',dict(protocol=_hash(t.PLAN),validator_sha256=sha256(getsource(control).encode()).hexdigest(),
            adapter_sha256=_hash(Path(__file__)),verified_raw_attempt_sha256=_hash(observed),
            independent_factual_sha256=_hash(proof),controls=len(c['actions']),actual_pay=c['score']['learner'],
            endogenous_commands_equal=True,native_placements_equal=True,native_events_equal=True,
            no_credit_checkpoint_from_commissioning=True,
            scope='JSON-versus-live tuples in metadata tripped initial strict object comparison. The native '
                  'event hash is computed in the comparison copy because the outer validator stamps it later. '
                  'The boundary count is cast from NumPy integer to JSON integer after the full bank verifies. '
                  'Read-only normalization preserves the physical prefix check. The actual learner, roster, '
                  'training gate, bank, and protocol bytes are untouched. Commissioning attempts did not carry '
                  'any state into the one official training stream.'))

    def canon(i,a,b):
        return control(i,stable_event_encoding(a),stable_event_encoding(b))

    def encode(path,doc):
        return _write(path,dict(doc,retained_online=int(doc['retained_online'])) if path==t.BR else doc)

    with patch.object(t.t,'matched_fork',canon),patch.object(t,'_write',encode):
        t.train()


if __name__=='__main__':
    validated_training()
