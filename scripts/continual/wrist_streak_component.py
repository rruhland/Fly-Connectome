"""CL1788 follow-up. Locate a full streak independently of the wrist tracker."""
from base64 import b64encode
from math import pi, sqrt
from pathlib import Path
import sys
from unittest.mock import patch

from . import wrist_streak_images as render
from .wrist_streak_images import ROOT

ROSTER = (*range(4,8), *range(12,16), *range(20,28))
PLAN = '8c416b072038d67016d070d8a3a394f3e510989b5ba75a6c05ddc088c7eaedc6'


def component(image):
    """No history, forecast, crop or renderer information."""
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (6,68,70), (31,255,255))
    n, labels, sizes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n == 1:
        return None
    k = int(sizes[1:,cv2.CC_STAT_AREA].argmax())+1
    area = sizes[k,cv2.CC_STAT_AREA]
    if area < 300:
        return None
    v, u = np.nonzero(labels == k)
    b, _, r = image[v,u].astype(float).T
    weight = np.maximum(0., r-b)
    if not weight.sum():
        return None
    return [float(np.average(z, weights=weight)) for z in (u,v)] + [sqrt(area/pi)]


def sample(i):
    import cv2

    if i not in ROSTER or render.digest(ROOT/'COMPONENT.md') != PLAN:
        raise ValueError('Unregistered case')
    source = ROOT/f'view-{i}.json.gz'
    result = ROOT/'results.json.gz'
    first, = [r for r in render.load(result)['events'] if r['index']==i and
              r['slot']==0 and r['name']=='original']
    old = render.load(source)
    wanted, illustrations = set(), set()
    for s in old['stream']:
        if s['cases']:
            wanted.update(v['digest'] for v in (s['original'], s['late'], *s['cases'].values()))
            if i < 8 and s['stamp']==first['wrist']:
                illustrations.update(v['digest'] for v in (s['original'], s['cases']['down'],
                                                           s['cases']['stationary']))
    records = {}
    original = render.measure

    def record(tracker, stamp, image):
        output = original(tracker, stamp, image)
        digest = output['digest']
        if digest in wanted:
            ball = component(image)
            info = dict(ball=ball, extent=render.pixels.extent(image, ball))
            if digest in illustrations:
                x, y = [round(t) for t in first['points']['carry']]
                ok, png = cv2.imencode('.png', image[y-100:y+100, x-100:x+100])
                assert ok
                info['illustration'] = dict(left=x-100, top=y-100,
                                             png=b64encode(png).decode('ascii'))
            records[digest] = info
        return output

    with patch.object(render, 'measure', record):
        assert render.acquire(i) == old
    assert records.keys() == wanted
    return dict(pins=render.pin([source, result, ROOT/'COMPONENT.md', Path(__file__)]),
                records=records)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for i in ROSTER[slice(*map(int, sys.argv[1:]))] if sys.argv[1:] else ROSTER:
        render.archive(ROOT/f'component-{i}.json.gz', sample(i))
        print(i, 'CPU seconds', render.cpu(), flush=True)
