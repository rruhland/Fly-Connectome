"""CL1817. Recompute opposite signs and rate constraints from public records."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from scripts.continual import motion_reserve as movement
from scripts.continual import motion_reserve_match as replay


def read():
    return json.loads((movement.ROOT/'results.json').read_bytes()),json.loads(
        gzip.decompress((movement.ROOT/'matched.json.gz').read_bytes()))


def test_inputs():
    for d in read():
        for path,h in d['pins'].items():
            buf = subprocess.check_output(['git','show',path]) if path==movement.HARDWARE else Path(path).read_bytes()
            assert sha256(buf).hexdigest()==h


def test_six_power_window():
    d,_ = read()
    for key,item in d['cycles'].items():
        seed,role = key.split('-')
        path = replay.first.ROOT/f'{role}-{int(seed)-181201}.json.gz'
        r, = json.loads(gzip.decompress(path.read_bytes()))
        assert movement.reserve(r)==item
        assert len(item['ticks'])==8 and 0<=item['a']<=item['either']<=24


def test_command_contrast():
    d,x = read()
    assert len(d['rows']['landing'])==48
    for k,rows in d['rows'].items():
        assert movement.summarize(rows)==d['summary'][k]
    assert replay.summarize(x['encoder'])==x['stats']['desk']
    for k,n in (('frequency',20),('landing',48)):
        assert len(x['replay'][k])==n
        for m in ('rest','counts','ready'):
            got = replay.summarize([r[m] for r in x['replay'][k]])
            assert got==x['stats'][k][m]
            assert got['4']['all']['n']==n*8
            assert got['4']['all']['positive']==0
    assert x['stats']['desk']['4']['all']['positive']==8
