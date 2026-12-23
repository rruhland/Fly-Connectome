"""Opt-in, local two-view evidence from the same buffers used by Ready."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
import time
import traceback
from zipfile import ZipFile

import cv2

from .checkpoint import atomic


class DropClips:
    """Capture up to two short intervals. Never encode on the control thread."""
    def __init__(self,count):
        if count not in (1,2):
            raise ValueError("Choose one or two drops")
        self.remaining = count
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="drop-clips")
        self.streams = None
        self.tails = {}
        self.until = None
        self.done = Event()

    def reset(self):
        # Ready runs for at most six seconds after activation. Bound both
        # cameras even if a device exceeds the normal 30 Hz rate.
        self.streams = (deque(maxlen=220),deque(maxlen=220))
        self.until = None

    def start(self):
        self.done = Event()
        if self.remaining:
            self.reset()

    def frame(self,index,stamp,image):
        for end,tail in tuple(self.tails.values()):
            if stamp<=end:
                tail[index].append((stamp,image))
        streams = self.streams
        until = self.until
        if streams is not None and (until is None or stamp<=until):
            # Immutable, full-resolution native images before preview annotation.
            source = streams[index]
            if until is None:
                while source and source[0][0]<stamp-.75:
                    source.popleft()
            source.append((stamp,image))

    def triggered(self,active):
        if self.remaining:
            self.until = active+6.5

    def save(self,path,active):
        if not self.remaining or self.streams is None or active is None or self.until is None:
            return
        self.remaining -= 1
        target = Path(path).parent.parent/"clips"/(Path(path).stem+".zip")
        streams = self.streams
        self.streams = None
        end = min(self.until,max(active+1.,time.perf_counter()+.45))
        self.tails[active] = end,streams
        self.until = None
        if self.remaining:
            self.reset()
        # The first short stroke can end well before the ball leaves the view.
        # Let the camera threads finish collecting the post-hold portion.
        try:
            self.pool.submit(self.finish,target,active,end,streams,self.done)
        except RuntimeError:
            self.tails.pop(active,None)
            traceback.print_exc()

    def finish(self,target,active,end,streams,done):
        done.wait(max(0.,min(1.05,end+.05-time.perf_counter())))
        self.tails.pop(active,None)
        write_clip(target,active,end,streams)

    def stop(self):
        self.done.set()
        self.streams = None
        self.tails.clear()
        self.until = None

    def close(self):
        self.stop()
        self.pool.shutdown(wait=False)


def write_clip(path,active,end,streams):
    try:
        metadata = dict(active=active)
        with atomic(path) as out, ZipFile(out,"w") as archive:
            for name,source in zip(("table","wrist"),streams,strict=True):
                frames = metadata[name] = []
                for stamp,image in tuple(source):
                    if not active-.60<=stamp<=end:
                        continue
                    ok,buf = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,95])
                    if ok:
                        key = f"{name}/{len(frames):03}.jpg"
                        frames.append(dict(stamp=stamp,key=key))
                        archive.writestr(key,buf.tobytes())
            archive.writestr("frames.json",json.dumps(metadata,allow_nan=False))
    except Exception:
        # Clip failures must not affect the motor owner or the learner checkpoint.
        traceback.print_exc()
