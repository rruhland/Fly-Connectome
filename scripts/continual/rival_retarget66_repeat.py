"""Replay and verify the selected +4 motor, leaving the +5 adapter and evidence intact."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import rival_retarget66_current as current, rival_retarget66_audit as audit
from .rival_retarget66_audit import ROOT, checked, lock, study


def path(panel):
    return ROOT/f"exact-{panel}.json.gz"


def run():
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(8200)
    files = {Path(__file__), ROOT/"CORRECTION.md", Path(current.__file__), Path(audit.__file__),
             Path(match.__file__), Path(match.witness.__file__)}
    lock.verify(files)
    with patch.object(audit, "actor", current), patch.object(audit, "path", path), match.native(files) as court:
        for key in ("stride", *study.SOURCE):
            if not path(key).exists():
                audit.panel(match, court, key, files.copy())
            else:
                checked(path(key), set())


def verify():
    from . import rival_retarget66_reissue as reissue
    with patch.object(reissue, "live", current), patch.object(audit, "path", path), \
            patch.object(reissue, "OUTPUT", ROOT/"exact-reissue.json"):
        reissue.run()


if __name__ == "__main__":
    {"native":run, "verify":verify}[sys.argv[1]]()
