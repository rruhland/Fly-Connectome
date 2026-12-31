"""Run the frozen depth panel through its specified wait1 JSON interface."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

from . import drop_curve108_depth as depth
from .drop_curve108_depth import ROOT, sim

LOCK = ROOT/'roundtrip_manifest.json'
FAILED = ROOT/'depth_proxy.json.gz'


def normalized(spec,j,kind):
    return json.loads(json.dumps(sample(spec,j,kind),allow_nan=False))


def store(path,data):
    data['pins'] = sim.pin({LOCK,depth.LOCK})
    save(path.with_name('json_'+path.name),data)


sample = depth.sample
save = sim.store


def main():
    depth.locked()
    if sys.argv[1]=='lock':
        groups = sim.read(FAILED)['groups']
        assert len(groups)==160 and all(not g['guarded']['accepted'] for g in groups)
        d = dict(note="The in-memory simulator used tuples for ball marks. The wait1 file reader "
                      "requires JSON lists. Original projection rejected all 2400. Interrupted the "
                      "corresponding render before completion. Serialize and deserialize each record "
                      "before review. Keep the same design, thresholds, held-out scenes and scorer.",
                 pins=sim.pin({Path(__file__),depth.LOCK,FAILED}))
        with LOCK.open('x') as f:
            json.dump(d,f,indent=2)
            f.write('\n')
    pins = json.loads(LOCK.read_bytes())['pins']
    assert sim.pin(map(Path,pins))==pins
    with patch.object(depth,'sample',normalized),patch.object(sim,'store',store):
        for name in sys.argv[1:]:
            if name in ('proxy','mjpg'):
                depth.run(name)


if __name__=='__main__':
    main()
