"""CL1151. Verify saved-image diagnostics against two independent simulation logs."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import level_view as test,held_view_score as archive

ROOT = Path('artifacts/cl1151_level_view')
SIM = ROOT.parent/'cl1150_first_view'


def verify(row,folder):
    g,role = row['g'],row['role']
    path = folder/f'view-{g}-{role}'
    assert [sha256((path/f'{i:02}.png').read_bytes()).hexdigest() for i in range(10)]==row['digests']
    frames = list(test.held_view.images(path))
    result = test.preview(frames)
    assert row['report']==result['original']
    result.update(g=g,role=role,started_before=row['started'])
    if role=='carry':
        offer = json.loads(gzip.decompress((SIM/f'part-{g}.json.gz').read_bytes()))[0]
        assert row['seed']==offer['seed'] and result['applied']==offer['leveling']['angle']
        matrix = test.cv2.getRotationMatrix2D((319.5,239.5),result['applied'],1.)
        marks = test.held_view.marks
        track = marks.PersistentStreak()
        result["static_differences"] = []
        for raw,mark in zip(frames,offer['detections'][:10],strict=True):
            image = test.cv2.warpAffine(raw,matrix,(640,480),borderMode=test.cv2.BORDER_REPLICATE)
            stamp = mark['gate']['stamp']
            static = marks.orange_ball(image)
            ball = track.locate(stamp,image)
            if ball is None:
                ball = marks.small_recovery(track,stamp,image)
            if static!=ball:
                result['static_differences'].append(stamp)
            center,_ = test.held_view.marks.black_face(image)
            assert (list(ball[:2]) if ball else None)==(mark['ball'][:2] if mark['ball'] else None)
            assert list(center)==mark['face'][:2]
        assert offer['visibility'][9]['valid']==result['preview']['latest'].get('edges',[False,False])
        result.update(started_after=any(t['started'] for t in offer['trace']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=archive.SOURCE)
    args = parser.parse_args()
    start = process_time()
    test.cv2.setNumThreads(1)
    source = archive.ROOT/'results.json'
    data = json.loads(source.read_text())
    files = {source,Path(__file__),Path(test.__file__),Path(test.blade_roll.__file__),
             *map(Path,data['pins']),ROOT/'PROTOCOL.md',*[SIM/f'part-{g}.json.gz' for g in range(4)]}
    rows = [verify(r,args.folder) for r in data['rows']]
    for r in rows:
        print(r['g'],r['role'],round(r['observed'],2),bool(r['original']['hints']),
              bool(r['preview']['hints']),r['started_before'],r.get('started_after'))
    result = dict(rows=rows,cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
