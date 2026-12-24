import json
from scripts.continual import finish_repeat as study


def test_each_open_trajectory_and_uninterrupted_height():
    originals=list(study.pending())
    data=json.loads((study.ROOT/'results.json').read_text())
    assert len(data['extensions'])==len(originals)
    for r in originals:
        path=study.ROOT/f"{r['seed']}-{r['role']}.json.gz"
        tail=study.old.play.read(path)
        row=study.base.join(r,tail)
        assert study.complete.compare(r,row)==tail
        record=study.describe(study.base.metrics(row))
        assert record in data['extensions']
        lo,hi=record['indices']
        hits=row['contacts'][lo-1:hi]
        assert len(hits)==record['length']
        assert all(h['speed']>.05 and h['rise']>=.045 for h in hits)
        assert min(h['radius'] for h in hits)>=0
        assert max(h['radius'] for h in hits)<=.076
        assert all(b['time']-a['time']>=.045 for a,b in zip(hits,hits[1:]))
