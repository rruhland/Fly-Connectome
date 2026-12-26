"""CL1143. Compare an offline setup check against actual paired early locks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import held_view as check,separation

ROOT = Path('artifacts/cl1143_held_view')
SOURCE = ROOT.parent/'cl1142_clear_desk'


def main():
    start = process_time()
    check.cv2.setNumThreads(1)
    examples = ROOT/'examples'
    examples.mkdir(exist_ok=True)
    rows = []
    files = {Path(__file__),Path(check.__file__),Path(check.marks.__file__),Path(separation.__file__),
             ROOT/'PROTOCOL.md',SOURCE/'PROTOCOL.md',Path(__file__).with_name('clear_desk.py')}
    for g in range(4):
        history = SOURCE/f'part-{g}.json.gz'
        files.add(history)
        offers = json.loads(gzip.decompress(history.read_bytes()))
        for role in ('texture','carry'):
            folder = SOURCE/f'view-{g}-{role}'
            paths = [folder/f'{i:02}.png' for i in range(10)]
            frames = list(check.images(folder))
            assert len(frames)==10
            first = next(r for r in offers if r['role']==role)
            for image,d in zip(frames,first['detections'][:10],strict=True):
                ball = check.marks.orange_ball(image)
                face,_ = check.marks.black_face(image)
                if ball and d['ball']:
                    assert list(ball[:2])==d['ball'][:2]
                if face is not None and d['face']:
                    assert list(face)==d['face'][:2]
            result = check.inspect(frames)
            early = first['visibility'][9]
            entry = dict(g=g,role=role,seed=first['seed'],report=result,
                         warning=bool(result['hints']),paired=early['valid']!=[True,True],
                         at=early['read'],started=any(t['started'] for t in first['trace']),
                         digests=[sha256(p.read_bytes()).hexdigest() for p in paths])
            rows.append(entry)
            if g==0 or (role=='carry' and g==3):
                # A single file supports inspection of the image only.
                p = examples/(f'side-{g}.png' if role=='carry' else f'side-{g}-texture.png')
                p.write_bytes(paths[-1].read_bytes())
                files.add(p)
            print(g,role,entry['warning'],entry['paired'],entry['started'])
    data = dict(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
                                for f in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
