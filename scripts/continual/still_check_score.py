"""CL1425. Reconstruct raw JPEG inputs and verify extracted reader."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import cv2
import numpy as np
from . import still_check as check, two_stills as render
from .still_check import ROOT


def images(i):
    packets = []
    encode = cv2.imencode
    def capture(ext,*args):
        ok,p = encode(ext,*args)
        if ext=='.jpg' and ok:
            packets.append(p.tobytes())
        return ok,p
    with patch.object(cv2,'imencode',capture):
        record = render.random_room(i)
    assert len(packets)==10
    return record,packets[5:],packets[:5]


def pack(files,example):
    kit = ROOT/'still-check.zip'
    entries = {'scripts/__init__.py':b'','scripts/continual/__init__.py':b''}
    for p in (Path(check.__file__),Path(check.marks.__file__),ROOT/'model.json',ROOT/'START.md'):
        files.add(p)
        name = p.name if p.name=='START.md' else str(p.resolve().relative_to(Path.cwd()))
        entries[name] = p.read_bytes()
    for k,batch in zip(('side','wrist'),example,strict=True):
        for i,p in enumerate(batch):
            entries[f'example/{k}/{i}.jpg'] = p
    with ZipFile(kit,'w') as archive:
        for name,b in sorted(entries.items()):
            archive.writestr(ZipInfo(name),b,compress_type=ZIP_DEFLATED)
    files.add(kit)
    with TemporaryDirectory() as tmp:
        with ZipFile(kit) as archive:
            archive.extractall(tmp)
        raw = subprocess.check_output([sys.executable,'-m','scripts.continual.still_check',
                                       'example/side','example/wrist','--json'],cwd=tmp)
    return json.loads(raw)


def main():
    cv2.setNumThreads(1)
    t = process_time()
    src = render.ROOT/'results.json'
    d = json.loads(src.read_text())
    files = {Path(__file__),src,ROOT/'PROTOCOL.md',*map(Path,d['pins'])}
    policy = dict(models=d['models'],examples=[r['wrist']+r['external'] for r in d['training']])
    (ROOT/'model.json').write_text(json.dumps(policy,allow_nan=False)+'\n')
    records = []
    for i,r in enumerate(d['tests']['independent']):
        original,s,w = images(i)
        assert all(original[k]==r[k] for k in original)
        report = check.review(s,w,policy)
        if not i:
            assert pack(files,(s,w))==report
        q = report['estimate']
        if q:
            assert abs(q['apparent_degrees']-r['pred']['both'])<1.e-9
        records.append(dict(seed=r['seed'],error=abs(q['apparent_degrees']-r['angle']) if q else None,**report))
    usable = [r for r in records if r['estimate']]
    def summary(rows):
        return dict(n=len(rows),mae=float(np.mean([r['error'] for r in rows])) if rows else None,
                    large=sum(r['error']>2 for r in rows))
    scores = {}
    for name,test in [('unfamiliar',lambda e:e['unfamiliar']),('disagreement',lambda e:e['disagreement_degrees']>2)]:
        scores[name] = [summary([r for r in usable if test(r['estimate'])==flag]) for flag in (False,True)]
    result = dict(records=records,metrics=scores,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(len(usable),scores,result['cpu'])


if __name__=='__main__':
    main()
