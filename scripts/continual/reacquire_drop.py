"""CL1630. Reacquire a held pose after one rejected release, in simulation only."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import release_window as timing,pause_match_images as fresh
from .pause_match_images import panel,ready_gate

ROOT = Path('artifacts/cl1630_reacquire_drop')
ORIGINAL = ready_gate.Shadow


def detection(modules,batches,keep):
    from . import desk_marks
    listener = ORIGINAL(modules)
    attempts = []
    restart = None
    for now,table,wrist in batches:
        if not attempts or restart is not None:
            if restart is not None:
                if keep:
                    assert listener.frames is not None
                    f = listener.desk.DeskFrames(listener.frames.track.blade,restart)
                    f.use_pause()
                    f.use_edge(enabled=True,grip=True,reactive=True,grip7=True)
                    listener.frames = f
                    listener.arms.clear()
                    listener.reads = 0
                    listener.done = False
                else:
                    listener = ORIGINAL(modules)
                restart = None
            tracker = desk_marks.PersistentStreak()
            hand = timing.sense.Support()
            flight = timing.Flight()
            start = now
            state = dict(start=start,locked=None,cue=None,outcome=None,stamp=None)
            attempts.append(state)
        before = len(listener.timeline)
        listener.observe(now,table,wrist)
        note = listener.timeline[-1] if len(listener.timeline)>before else {}
        if note.get('changed'):
            state.update(outcome='reference',end=now)
            break
        if note.get('locked') and state['locked'] is None:
            state['locked'] = now
        if 'release' in note:
            state.update(cue=now,stamp=note['release'])
        for t,image in table:
            mark = tracker.locate(t,image)
            if mark is None:
                mark = desk_marks.small_recovery(tracker,t,image)
            signal = hand.observe(t,image,mark,now)
            flight.read(dict(read=now,stamp=t,mark=mark,support=signal),state['stamp']==t)
            if 'full' in flight.decided:
                if flight.decided['full'] is not None:
                    state.update(outcome='confirmed',end=now,trace=flight.trace)
                    return dict(at=now,attempts=attempts)
                state.update(outcome='rejected',end=now,trace=flight.trace)
                restart = now
                break
            if flight.cue is not None and t-flight.cue>.080:
                state.update(outcome='timeout',end=now,trace=flight.trace)
                restart = now
                break
        if restart is not None and len(attempts)==2:
            break
    return dict(at=None,attempts=attempts)


def run(g):
    import cv2
    from . import desk_marks
    cv2.setNumThreads(1)
    files = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in
           (timing,timing.score,timing.sense,timing.envelope,panel,ready_gate,desk_marks,fresh))]
    examples = []
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    with ready_gate.pinned() as modules:
        pins = modules.pins.copy()
        for new in (False,True):
            path = (fresh.ROOT if new else panel.ROOT)/f'room-{g}.json.gz'
            files.append(path)
            prior = json.loads(gzip.decompress(path.read_bytes()))['rows']
            for kind in ('abort','carry' if g%2==0 else 'pickup'):
                batches = []
                class Observe(ORIGINAL):
                    def observe(self,now,table,arm):
                        batches.append((now,table,arm))
                        super().observe(now,table,arm)
                with patch.object(ready_gate,'Shadow',Observe):
                    r = fresh.trial(g,kind,model,modules) if new else panel.render(g,kind,model,modules)
                old, = [z for z in prior if z['kind']==kind]
                for k in ('prefix','timeline','history','research','ready','deadline','release'):
                    assert json.loads(json.dumps(r[k]))==old[k],k
                ref = timing.trial(old)['times']['full']
                views = {k:detection(modules,batches,k=='keep') for k in ('keep','restart')}
                for v in views.values():
                    initial = v['attempts'][0]
                    assert initial['cue']==old['ready']
                    assert (initial.get('end') if initial['outcome']=='confirmed' else None)==ref
                record = {k:r[k] for k in ('seed','kind','prefix','ready','release','deadline','research')}
                examples.append(dict(record,initial=ref,views=views))
                print(r['seed'],kind,ref,[a['at'] for a in views.values()],process_time(),flush=True)
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    with (ROOT/f'room-{g}.json').open('x') as f:
        json.dump(dict(rows=examples,pins=pins,cpu=process_time()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    run(int(sys.argv[1]))
