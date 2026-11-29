"""Lightweight, physics-free I/O for fitting the recorded optical projections."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path("artifacts/tt126_far_reversal")
SOURCE=Path("artifacts/tt107_continued_interception/live.json.gz")
PLAN=ROOT/"protocol.json"
OUT=ROOT/"clock.json.gz"
DT=1./60.


def _read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as f:return json.load(f)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path,value):
    z=(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n").encode()
    p=path.with_name(path.name+".tmp")
    p.write_bytes(gzip.compress(z,mtime=0) if path.suffix==".gz" else z);p.replace(path)
