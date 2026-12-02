"""Witness held TT260 comparisons while reusing the exact independently verified record."""
from unittest.mock import patch

from . import tt260_reachable_transfer as t, tt260_record_witness as w
from .tt4_transfer_trial import _hash, _read


def run():
    stored=_read(w.RECORD)
    if (stored["protocol"]!=_hash(t.PLAN) or stored["clearance"]["penetration_samples"]
            or not stored["one_native_launch"] or stored["online_updates"]
            or (stored["arm"],stored["opponent"])!=(120,120)):
        raise ValueError("Recorded exact-CAD witness did not qualify for reuse")
    native=t.witness.replay_case
    def from_record_or_replay(ready,profile,c,r):
        if t.digest_json([c,r])!=stored["receipt_digest"]:
            return native(ready,profile,c,r)
        if r["tt243"]["event_sha256"]!=stored["event_hash"] or t.digest_json(r["placements"])!=stored["placement_hash"]:
            raise ValueError("Record's native action and placement provenance changed")
        return dict(card=c, own=stored["arm"],returns=stored["alternating"],event_sha256=stored["event_hash"],
                    contacts=stored["blade_contacts"],simulation_s=stored["simulation_s"],launches=1,
                    clearance=stored["clearance"],reused_exact_record=_hash(w.RECORD))
    with patch.object(t.witness,"replay_case",from_record_or_replay):
        t.verify()


if __name__=="__main__":
    run()
