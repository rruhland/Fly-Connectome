"""Evaluate registered pair replay against the outside exposure, separately."""
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from . import staggered_capture as capture,staggered_preflight as probe
from .staggered_capture import ROOT


def scores(root,stress):
    meta = json.loads((root/'frames.json').read_text())
    rng = np.random.default_rng(466)
    inputs = []
    for i,r in enumerate(meta):
        r['ready_ns'] += int(rng.integers(0,10_000_001))
        if not stress or (i+1)%7:
            inputs.append((i,r))
    def stall(j):
        return 80_000_000 if stress and (j+1)%19==0 else 0
    result = probe.replay(root,[r for i,r in inputs],stall=stall)
    reference = np.asarray(json.loads((root/'truth.json').read_text()))
    assert len(reference)==len(meta)
    common = []
    times = []
    for (i,r),row in zip(inputs,result['frames'],strict=True):
        if 'processing_ms' in row:
            times.append(row['processing_ms'])
        if row['status'] in ('late','backlog'):
            assert 'both' not in row and 'outside' not in row
        if 'outside' in row and 'both' in row:
            common.append([i]+[float(np.linalg.norm(reference[i]-row[k])*1000) for k in ('both','outside')])
    def stats(rows):
        return dict(n=len(rows),mm=np.percentile(np.array(rows)[:,1:],[50,95],axis=0).tolist() if rows else None)
    return dict(stress=stress,available=result['counts'],omitted=len(meta)-len(inputs),
                early=stats([r for r in common if r[0]<=6]),all=stats(common),
                ms=np.percentile(times,[50,95,99,100]).tolist())


def report(roots):
    assert len(roots)==2
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(capture.__file__),Path(probe.__file__),
             Path(probe.vision.__file__),Path(probe.old.__file__),Path(probe.vision.fast_white.__file__),
             Path(probe.vision.fast_white.__file__).with_suffix('.cpp')]
    rows = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.append(path)
        original = capture.audit.load(path)[0]['record']
        digest = sha256()
        meta = json.loads((root/'frames.json').read_text())
        for row in meta:
            digest.update(np.load(root/row['file'],allow_pickle=False).tobytes())
        assert len(meta)==(original['stats']['ticks']-1)//2
        # A final exposure without a subsequent encoder sample cannot be paired.
        if original['stats']['ticks']%2==0:
            digest.update(np.load(root/f'{len(meta)*2}.npy',allow_pickle=False).tobytes())
        else:
            digest.update(np.load(root/'tail.npy',allow_pickle=False).tobytes())
        assert digest.hexdigest()==original['capture_sha256']
        pair = [scores(root,v) for v in (False,True)]
        print(i,pair)
        rows.append(pair)
    passed = all(pair[0]['all']['mm'] and all(a<b for a,b in pair[0]['all']['mm']) for pair in rows)
    pins = {str(p.resolve().relative_to(Path.cwd())):capture.study.snapshot.digest(p) for p in files}
    result = dict(rows=rows,passed=passed,pins=pins)
    print('passed',passed)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    report(list(map(Path,sys.argv[1:])))
