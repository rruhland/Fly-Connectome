"""Compare offline pixels and reconstructed public packets to CL434."""
from pathlib import Path
import sys
import json
from time import process_time
import numpy as np
from . import camera_replay as replay,camera_fixture as fixture,ball_effect_score as score

ROOT = Path('artifacts/cl440_camera_replay')


def check(i,folder,detect=replay.read):
    source = fixture.study.ROOT/f'online-{i}.json.gz'
    d = score.load(source)
    lag = fixture.design.Case(**d['case']).condition()[1]
    data = d['record']
    r = replay.audit(folder,detect)
    seq = r.pop('observations')
    assert r['accepted_sha256']==data['pair_sha256']
    assert [k for k,p in seq]==data['views']
    verified = 0
    for j,(kind,pos) in enumerate(seq):
        tick = 2*j+lag
        if tick>=len(data['history']):
            break
        last = seq[j-1][1] if j else None
        packet = data['history'][tick][0]
        if pos is None or last is None:
            assert packet is None
        else:
            np.testing.assert_allclose(np.r_[pos,np.subtract(pos,last)*30],packet,rtol=0.,atol=1.e-10)
            verified += 1
    return dict(**r,verified=verified)


if __name__=='__main__':
    begin = process_time()
    paths = [ROOT/'PROTOCOL.md',Path(__file__),Path(replay.__file__),Path(fixture.__file__),
             Path(score.__file__),*[fixture.study.ROOT/f'online-{i}.json.gz' for i in range(2)]]
    from .achieved_drop import digest
    results = [check(i,f) for i,f in enumerate(sys.argv[1:])]
    assert len(results)==2
    report = dict(cases=results,cpu=process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths})
    print(results)
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
