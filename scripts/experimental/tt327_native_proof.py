"""Repeat the issued motor commands without running the preparation policy."""
from . import tt327_effect_attribution as effect, tt330_tracking_preparation as tracking
from .tt278_fresh_cell_transfer import replay_record
from .tt4_transfer_trial import _hash, _read, _write


def run():
    for root,roles in ((effect.ROOT,effect.ROLES),(tracking.ROOT,("tracking",))):
        results={}
        for role in roles:
            path=root/(role+".json.gz")
            tape=_read(path)
            if len(tape["rows"])!=len(tape["cards"]):
                raise ValueError("Partial branch")
            results[role]=dict(source=_hash(path),rows=[replay_record(role,tape,r) for r in tape["rows"]])
        _write(root/"native-replay.json",dict(protocol=_hash(root/"protocol.json"),roles=results))


if __name__=="__main__":
    run()
