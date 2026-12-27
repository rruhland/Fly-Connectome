"""CL1738. Create and verify a local standard-library zip application."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from .sparse_motion_score import ROOT,score,tool

PACKAGE = ROOT/'sparse-review.zip'


def write_zip(target,files,mode):
    with ZipFile(target,mode) as z:
        for name,blob in files.items():
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            z.writestr(info,blob,compress_type=ZIP_DEFLATED)


def contents():
    code = {'__main__.py':Path(tool.__file__).read_bytes()}
    for mod in (score.fit.base,score.fit,tool.reader):
        f = Path(mod.__file__)
        code[f.name] = f.read_bytes()
    zipapp = BytesIO()
    write_zip(zipapp,code,'w')
    records = json.loads(gzip.decompress((score.convert.SOURCE/'prior-0.json.gz').read_bytes()))
    example = score.cadence.thin(score.convert.convert(records[0]),2,(0,))
    return {'sparse.pyz':zipapp.getvalue(),'START.md':(ROOT/'START.md').read_bytes(),
            'example.json':(json.dumps(example,allow_nan=False,separators=(',',':'))+'\n').encode()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    args = p.parse_args()
    files = contents()
    if args.record:
        write_zip(PACKAGE,files,'x')
    with ZipFile(PACKAGE) as z, tempfile.TemporaryDirectory() as tmp:
        assert z.namelist()==list(files)
        for name,blob in files.items():
            assert z.read(name)==blob
            (Path(tmp)/name).write_bytes(blob)
        cmd = [sys.executable,'-I','-B','sparse.pyz','example.json']
        report = json.loads(subprocess.check_output(cmd+['--json'],cwd=tmp))
        assert report['drops']==[tool.screen(json.loads(files['example.json']))]
        print(subprocess.check_output(cmd,cwd=tmp,text=True))


if __name__=='__main__':
    main()
