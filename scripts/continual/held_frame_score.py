"""CL1189. Replay simulated cameras and compare pre-drop photos with activation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import cv2

from . import release_span as run,held_frame as tool,separation
from .release_span import play

ROOT = Path('artifacts/cl1189_held_frame')


def capture(g,study,roles):
    rows = []
    original = play.episode
    previous = [r for r in play.sim.play.read(study.path(g)) if r['role'] in roles]
    def verify(path,current):
        assert path==study.path(g)
        current = json.loads(json.dumps(current,allow_nan=False))
        for r,s,x in zip(current,previous,rows,strict=True):
            assert (r['role'],r['seed'])==(s['role'],x['seed'])
            assert r['trace']==s['trace'] and r['contacts']==s['contacts']
            assert [d['gate']['stamp'] for d in s['detections'][:10]]==x['stamps'][0]
            assert s['detections'][9]['gate']['read']<0
            x.update(started=any(t['started'] for t in s['trace']),held=s['level'] is None,
                     first=s['offer']==0,role=s['role'],paired=s['visibility'][9]['valid'])
    @contextmanager
    def episode(engine,g,item,last,learner):
        with original(engine,g,item,last,learner) as out:
            cls = play.sim.play.desk.optics.Stream
            image = cls.image
            frames,stamps = [[],[]],[[],[]]
            def snapshot(self,stamp,sample):
                picture = image(self,stamp,sample)
                k = int(self.wrist)
                if len(frames[k])<10:
                    assert stamp<0
                    frames[k].append(cv2.rotate(picture,cv2.ROTATE_90_CLOCKWISE) if k else picture.copy())
                    stamps[k].append(stamp)
                return picture
            with patch.object(cls,'image',snapshot):
                yield out
            assert len(frames[0])==len(frames[1])==10
            seed = item[0][0]['seed']
            ref = previous[len(rows)]
            assert ref['seed']==seed
            assert [d['gate']['stamp'] for d in ref['detections'][:10]]==stamps[0]
            assert min(stamps[1])>=-.475 and max(stamps[1])<-.009
            report = tool.review(*frames)
            rows.append(dict(seed=seed,stamps=stamps,review=report))
            if study is run and learner.hand_delta>0 and seed in (118401,118403):
                for label,seq in zip(('side','wrist'),frames,strict=True):
                    if not cv2.imwrite(str(ROOT/f'{seed}-{label}.png'),seq[-1]):
                        raise OSError(ROOT)
    with (patch.object(play.sim.play,'save',verify),patch.multiple(play,episode=episode,ROLES=roles)):
        play.generate(g)
    assert len(rows)==len(roles)*9 and all('started' in r for r in rows)
    return rows


def worker(g):
    start = process_time()
    with run.setup(g):
        rows = capture(g,run,run.ROLES)
    with run.prior.setup(g):
        rows += capture(g,run.prior,('measured',))
    return rows,process_time()-start


def grade(rows):
    active = [r for r in rows if not r['held']]
    def count(group):
        return dict(n=len(group),miss=sum(not r['started'] for r in group),
                    caught=sum(not r['started'] and bool(r['review']['flags']) for r in group),
                    extra=sum(r['started'] and bool(r['review']['flags']) for r in group),
                    reasons=Counter(f for r in group for f in r['review']['flags']))
    holds = [r for r in rows if r['held']]
    assert len(active)==32 and len(holds)==4 and not any(r['started'] for r in holds)
    return dict(all=count(active),first=count([r for r in active if r['first']]),
                holds_flagged=sum(bool(r['review']['flags']) for r in holds))


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        blocks,cost = zip(*pool.map(worker,range(4)),strict=True)
    rows = sum(blocks,[])
    scores = {k:grade([r for r in rows if r['role']==k]) for k in (*run.ROLES,'measured')}
    source = run.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),source,*map(Path,json.loads(source.read_text())['pins']),
             *[Path(m.__file__) for m in (tool,tool.view,tool.view.marks,separation)],*ROOT.glob('*.png')}
    data = dict(rows=rows,summary=scores,cpu=sum(cost)+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(scores,data['cpu'])


if __name__=='__main__':
    main()
