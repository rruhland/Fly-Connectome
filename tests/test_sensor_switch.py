from hashlib import sha256
import json
from scripts.continual import sensor_switch as sim, sensor_switch_score as score


def test_change_on_next_receipt_only():
    base=sim.optics.Sensor()
    p=dict(initial=40,age=60,shutter=46,level=.70)
    hits=[dict(time=.15),dict(time=.4)]
    for stamp in (.25,.4):
        assert sim.sensor_at(base,stamp,hits,**p)==base
    after=sim.sensor_at(base,.405,hits,**p)
    assert (after.age,after.shutter,after.gain)==(.060,.046,base.gain)
    assert sim.sensor_at(after,.4,hits,**p)==base
    assert sim.sensor_at(base,.9,hits[:1],**p)==base


def test_matched_roster_and_exact_horizon():
    data=json.loads((sim.ROOT/'results.json').read_text())
    records=[]
    for i in range(4):
        path=sim.ROOT/f'part-{i}.json.gz'
        assert sha256(path.read_bytes()).hexdigest()==data['hashes'][str(path)]
        first={}
        for (key,p),r in zip(sim.plans(i),sim.play.read(path),strict=True):
            assert all(r[k]==v for k,v in {**key,**p}.items())
            score.prior.common(first.setdefault(r['seed'],r),r)
            assert r['trace'][-1]['i']==59 and r['contacts'][-1]['time']<=2
            records.append(r)
    assert len(records)==64
    contrasts,pairs=score.compare(records)
    assert pairs==data['pairs'] and contrasts==data['contrasts']
    assert all(v['n']==32 for v in contrasts.values())
