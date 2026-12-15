"""CL138. Select a handle in RGB by proximity to the visible blade."""
from pathlib import Path
import numpy as np
from scipy import ndimage
from . import handle as h
from .handle import prior,_read,_write,digest

ROOT = Path('artifacts/cl138_tool_view')
PLAN = ROOT/'PROTOCOL.md'
live = prior.job.live
ROLES = ('local','original','axis','area','last','reverse','wins','faults')


def regions(rgb):
    red = prior.vision.v.cap.red(rgb)
    r,g,b = rgb.astype(float).transpose(2,0,1)
    brown = (r>36)&(g>=.65*r)&(g<=.9*r)&(b>=.43*r)&(b<=.64*r)
    labels,n = ndimage.label(brown)
    sizes = np.bincount(labels.ravel(),minlength=n+1)
    sizes[0] = 0
    largest = labels==sizes.argmax() if n else np.zeros_like(red)
    close = ndimage.binary_dilation(red,np.ones((3,3)),iterations=2)
    adjacent = np.unique(labels[close&brown])
    selected = labels==adjacent[sizes[adjacent].argmax()] if len(adjacent) else np.zeros_like(red)
    return red,largest,selected


def features(rgb):
    red,_,local = regions(rgb)
    original,raw,area = h.describe(rgb)
    relative = None
    if local.any() and area is not None:
        p,w = h.rays(red)
        center = w@p
        center /= np.linalg.norm(center)
        handle = h.axis(*h.rays(local),center)
        relative = h.angle(np.cross(handle,center),h.axis(p,w,center),center)
    return [relative,original,raw,area]


def direction(memory,feature,role='local'):
    if role=='last':
        return memory[-1][1] if memory else 0.
    col = {'original':1,'axis':2,'area':3}.get(role,0)
    pool = [(x,v) for x,v,won in memory if role not in ('wins','faults') or won==(role=='wins')]
    match = h.recall(pool,feature,col)
    amount = prior.job.FIXED.get(match,0.)
    return -amount if role=='reverse' else amount


def examples(files):
    memory = []
    meta = live.ROOT/'results.json'
    files.add(meta)
    pins = _read(meta)['pins']
    for slot,i in prior.BLOCK:
        folder = live.folder(slot,'carry')
        plan = folder/'fixed.json'
        src = folder/f'fixed-{i:02}.json.gz'
        files.update([plan,src,folder/f'grip-{i:02}.npz'])
        assert digest(plan)==pins[str(plan)] and digest(src)==_read(plan)['files'][i]
        g = _read(src)
        image = prior.frame(folder,i,g)
        event = prior.evidence(g,'warm')
        if event:
            memory.append((features(image),event['value'],event['legal']))
    return memory
