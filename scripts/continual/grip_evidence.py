"""CL1621. Compare the original hand templates with two lowered side templates."""
import numpy as np

ORIGINAL = ((8,64,14,36),(6,20,27,53),(53,67,27,53))
LOWER = tuple((left,right,start+16,end+16) for left,right,start,end in ORIGINAL[1:])


def scores(before, after, down, tiles):
    """Expose the individual decisions of bounce_smear.fingers, including missing votes."""
    import cv2
    a,top = before
    b,clip = after
    if a.shape!=(89,73) or b.shape!=a.shape or not .25<down<3.5:
        raise ValueError('Expected two registered grip patches at the departure')
    result = []
    for left,right,start,end in tiles:
        start = max(start,top,clip)
        if end-start<9:
            result.append(dict(missing='clipped'))
            continue
        template = a[start:end,left:right]
        std = float(template.std())
        if std<7.:
            result.append(dict(missing='contrast',std=std))
            continue
        low = max(clip,start-14)
        high = min(89,end+round(16*down)+4)
        matrix = cv2.matchTemplate(b[low:high,left-3:right+3],template,cv2.TM_CCOEFF_NORMED)
        line = matrix.max(axis=1)
        dy = np.arange(len(line))+low-start
        stationary = line[dy<=max(1,round(4*down))]
        moving = line[abs(dy-round(16*down))<=2]
        if not len(stationary) or not len(moving):
            result.append(dict(missing='range',std=std))
            continue
        result.append(dict(std=std,fixed=float(stationary.max()),moving=float(moving.max())))
    return result


def vote(matches):
    valid = [(s['fixed'],s['moving']) for s in matches if 'missing' not in s]
    if any(b>.78 and b-a>.045 for a,b in valid):
        return 'attached'
    if any(a>.87 and a-b>.07 for a,b in valid):
        return 'separate'
    return None


def veto(before,after,down):
    """An additional objection to an existing cue. No release decision."""
    if before is None or after is None or not .25<down<3.5:
        return False
    return vote(scores(before,after,down,LOWER))=='attached'
