"""CL254. Check the streaming, export and archival witnesses."""
from pathlib import Path
from . import serve_stream_test as test
from .serve_stream_test import ROOT,BANK,digest,_read,_write,prior,repeat


def report():
    files = {Path(__file__),Path(test.__file__),ROOT/'export.json',BANK}
    rows = []
    cpu = 0.
    for path in [ROOT/'export.json']+[ROOT/f'optical-{i}.json' for i in range(4)]:
        files.add(path)
        data = _read(path)
        assert all(digest(k)==h for k,h in data['pins'].items())
        rows.extend(data.get('rows',[]))
        cpu += data.get('cpu',0.)
    rows.sort(key=lambda r:(r['group'],r['index']))
    assert len(set(r['launch'] for r in rows))==64
    practice,_,_ = prior.load(files)
    for g,base in enumerate((prior.ROOT,repeat.ROOT)):
        path = base/'results.json'
        files.add(path)
        for i,ref in enumerate(_read(path)['records']['nearest']):
            r = rows[32*g+i]
            assert (r['group'],r['index'],r['launch'])==(g,i,ref['launch'])
            assert r['choice']==ref['action'] and r['won']==ref['legal']
            assert [practice[r['neighbor']][0]]==ref['neighbors']
    return dict(starts=len(rows),legal=sum(r['won'] for r in rows),changed=sum(bool(r['choice']) for r in rows),
                gripper_peak=max(r['gripper'] for r in rows),cpu=cpu,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print({k:v for k,v in out.items() if k!='pins'})
