"""Optional pipeline. Cache full native witnesses only for already recorded matches.

This command can never issue the 24-game report. Always run the normal verify
command afterwards. It checks each individual witness key and complete series.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

from . import rally_continuation95 as app


class PrefixComplete(Exception):
    pass


def warm(role,n):
    if n not in range(1,24):
        raise ValueError("only prefixes before final assembly")
    native=app.proof.witness
    full=native.verify
    def prefix(paths,deck,out):
        with TemporaryDirectory() as d:
            full(paths[:n],deck,Path(d)/"partial.json")
        raise PrefixComplete
    with patch.object(native,"verify",prefix):
        try:
            app.witness.verify(role,app)
        except PrefixComplete:
            return
    raise AssertionError("partial prefix accepted as full")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    warm(sys.argv[1],int(sys.argv[2]))
