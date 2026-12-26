"""Review the framing of a held ball from two folders of saved camera stills."""
import argparse
import json
from pathlib import Path
from . import held_view as view

NOTICE = ('Framing only. These views are checked separately. No synchronization, release or '
          'safety decision. No camera or motor connection.')
ADVICE = {
    'duplicate':'Check capture freshness. Duplicate frames interrupt the stationary reference.',
    'side_only_missing':'The wrist sees an orange ball and the side sees the paddle. Check the top of the side view for cropping and check for occlusion. Keep the paddle visible.',
    'ball':'Check the ball color, exposure and framing in the side view.',
    'face':'Keep the entire dark face and red rim in the side view.',
    'wrist':'Check the gripper camera orientation and visibility of the held ball.',
    'top':'Leave more space above the ball in the side picture. The detector needs the area above the fingers.',
    'alignment':'Check the camera angle. The ball should appear above the middle of the paddle.',
    'edge':'Check finger visibility against the background on both sides of the ball.',
    'stability':'Use a sequence showing a stationary ball in both views.',
}


def review(side,wrist):
    a,b = view.inspect(side),view.inspect(wrist,True)
    x,y = a['latest'],b['latest']
    flags = []
    if a['counts']['duplicates'] or b['counts']['duplicates']:
        flags.append('duplicate')
    if 'face_px' not in x:
        flags.append('face')
    if 'ball_px' not in y:
        flags.append('wrist')
    margin = None
    if 'ball_px' not in x:
        flags.append('side_only_missing' if 'face_px' in x and 'ball_px' in y else 'ball')
    else:
        _,v,r = x['ball_px']
        margin = round(v-1.3*r,2)
        if margin<0:
            flags.append('top')
        if 'face_px' in x and 'edges' not in x:
            flags.append('alignment')
        elif 'edges' in x and not all(x['edges']):
            flags.append('edge')
    if not x.get('steady') or b['counts']['ball']<5:
        flags.append('stability')
    return dict(side=a,wrist=b,top_margin_px=margin,flags=flags,advice=[ADVICE[f] for f in flags])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side',type=Path)
    parser.add_argument('wrist',type=Path,help='Raw camera orientation before left rotation')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        result = review(view.images(args.side),view.images(args.wrist))
    except (ValueError,OSError,view.cv2.error) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,**result),allow_nan=False))
        return
    print(NOTICE)
    for name in ('side','wrist'):
        c = result[name]['counts']
        print(f"{name.title()} camera saw a ball in {c['ball']} of {c['total']} pictures.")
    if result['top_margin_px'] is not None:
        print(f"Side view has {result['top_margin_px']:+.1f} px beyond the required upper strip.")
    for line in result['advice'] or ['No framing issue detected in this sample.']:
        print(line)


if __name__=='__main__':
    main()
