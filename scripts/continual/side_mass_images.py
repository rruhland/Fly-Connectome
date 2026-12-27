"""CL1793. Read the original delivered history and record area before every decision."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import side_mass as reader, side_mix_images as archive
from .side_mass import ROOT
from .side_mix_images import cpu, digest, study, host_delivery

LOCK = 'a4df234b2e6812fb067fd77f1494ae008e6ac8e73f13a214a6dca570899ba98b'


def run(i):
    start = cpu()
    assert digest(ROOT/'PROTOCOL.md')==LOCK
    path = ROOT/f'areas-{i}.json'
    case = archive.ROOT/f'replay-{i}.json'
    old = json.loads(case.read_bytes())
    assert all(digest(k)==v for k,v in old['pins'].items())
    mode = 'prior' if i<24 else 'select'
    src = study.ROOT/f'{mode}-{i}.json.gz'
    player, = json.loads(gzip.decompress(src.read_bytes()))
    actual = {r['gate']['stamp']:r['ball'] for r in player['detections']}
    targets = {r['stamp']:r for r in old['records']}
    records = []
    observer = reader.Reader()

    def observed():
        class Side(host_delivery.Images):
            def read(self,*args,**kwargs):
                for row,wrist in super().read(*args,**kwargs):
                    t = row['stamp']
                    if t in actual and t<=max(targets):
                        data = observer.read(t,row['image'],actual[t])
                        if t in targets:
                            reference = targets[t]
                            assert data['mark']==reference['evidence']['genuine']['answers']['learn']['mark']
                            assert all(data[k]==reference[k] for k in ('forecast','color','radius'))
                            records.append(dict(t=t,area=data['area'],n=data['n']))
                    yield row,wrist
        return patch.object(host_delivery,'Images',Side)

    def verify(dst,data):
        assert dst==src and json.loads(json.dumps(data,allow_nan=False))==[player]

    with (study.config(mode),study.trial.condition(i,mode,[],[]) as ctx,
          observed(),patch.object(ctx.play.sim.play,'save',verify)):
        ctx.play.generate(study.trial.group(i))
    assert len(records)==3
    files = {Path(__file__),Path(reader.__file__),Path(reader.side_mix.__file__),
             ROOT/'PROTOCOL.md',src,case,Path(archive.__file__)}
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    with path.open('x') as f:
        f.write(json.dumps(dict(i=i,records=records,cpu=cpu()-start,pins=pins),allow_nan=False)+'\n')
    print(i,round(cpu()-start,1),flush=True)


if __name__=='__main__':
    for i in range(*map(int,sys.argv[1:])):
        if not (ROOT/f'areas-{i}.json').exists():
            run(i)
