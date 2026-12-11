"""Compare outcome credit against the same rule with permuted horizons."""
from pathlib import Path
from unittest.mock import patch

from . import tt614_horizon_control as C, tt613_report as R
from .tt4_transfer_trial import _read, _write, _hash


def main():
    T = C.T
    normal = T.ROOT/"summary.json"
    actual = _read(normal)["results"]["carry"]
    T.check()
    first = _read(T.path("carry",0))
    with patch.multiple(T,ROOT=C.ROOT,PLAN=C.PLAN,Memory=C.Permuted):
        p = T.check()
        comparison = R.study(C.ROLE,p)
        other = _read(T.path(C.ROLE,0))
    # The first policy and cue must be identical through the first public reward.
    a,b = first["points"][0],other["points"][0]
    t = a["credit"][0]["t"]+1
    assert a["credit"][0]==b["credit"][0] and a["actions"][:t]==b["actions"][:t]
    out = R.compare(actual,comparison)
    passed = out["total_delta"]>0 and out["median_delta"]>0
    _write(C.ROOT/"summary.json",dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),comparison=_hash(normal),
                                      control=comparison,carry_vs_control=out,first_equal=t,passed=passed))
    print(comparison["scores"],comparison["median"],comparison["total"],comparison["zeros"],out,passed)


if __name__=="__main__":
    main()
