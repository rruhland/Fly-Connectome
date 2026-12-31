"""CL1994. Private synthetic Ready optics, separate from the observer."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import cos, sin

import numpy as np

from . import desk_cameras as camera


def pitch(theta):
    c,s = cos(theta),sin(theta)
    return np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])


def roll(lens,theta):
    u,v,z = lens.axes
    return replace(lens,axes=np.array([cos(theta)*u+sin(theta)*v,cos(theta)*v-sin(theta)*u,z]))


@lru_cache(maxsize=8)
def texture(room,style):
    import cv2
    rng = np.random.default_rng(70100+room)
    image = np.full((1100,1400,3),174,np.uint8)
    if style=="plain":
        return image
    # Unoriented irregular painted texture supplies optical flow without
    # a known vertical. The separate panel condition adds structured edges.
    for _ in range(450):
        center = tuple(rng.integers([0,0],[1400,1100]))
        axes = tuple(rng.integers([3,6],[34,20]))
        shade = int(rng.integers(100,231))
        cv2.ellipse(image,center,axes,rng.uniform(0.,180.),0.,360.,
                    (shade,shade,shade),-1,cv2.LINE_AA)
    if style=="texture":
        return image
    if style=="office":
        for _ in range(18):
            x,y = rng.integers([0,0],[1270,960])
            width,height = rng.integers([90,130],[425,504])
            shade = tuple(map(int,rng.integers(101,224,3)))
            cv2.rectangle(image,(x,y),(x+width,y+height),shade,-1)
            cv2.rectangle(image,(x,y),(x+width,y+height),(86,87,87),6)
            for v in range(int(y+23),int(y+height-7),46):
                cv2.line(image,(x+18,v),(x+width-18,v),(125,120,114),4)
        for _ in range(15):
            x,y = rng.integers([0,0],[1399,1099])
            u,v = rng.integers([0,0],[299,299])
            cv2.line(image,(x,y),(x+u,y+v),(205,185,181),5)
        return image
    if style!="panels":
        raise ValueError("Unknown background")
    x = 0
    while x<1400:
        width = int(rng.integers(65,171))
        shade = tuple(map(int,rng.integers(111,210,3)))
        for _ in range(2):
            top = int(rng.integers(1,850))
            height = int(rng.integers(150,430))
            cv2.rectangle(image,(x,top),(x+width-4,top+height),shade,-1)
            cv2.rectangle(image,(x,top),(x+width-4,top+height),(86,87,87),6)
        cv2.line(image,(x,0),(x,1099),(94,91,98),7)
        x += width
    return image


def background(lens,room,style,tilt=0.):
    import cv2
    wrist = lens.width==480
    centers = ([[u,.94,z] for u,z in [(-1.86,2.07),(1.86,2.07),(1.86,-1.15),(-1.86,-1.15)]]
               if wrist else [[-.66,u,z] for u,z in [(-1.37,1.),(1.37,1.),(1.37,-1.),(-1.37,-1.)]])
    points = np.asarray(centers)@pitch(tilt).T
    # Form a projective mapping directly, even when a far wall corner is
    # behind the camera. All visible pixels are from the forward half.
    q = (points-lens.eye)@lens.axes.T
    pixels = q[:,:2]*lens.focal/q[:,2:] + .5*np.array([lens.width-1,lens.height-1])
    start = np.float32([[0,0],[1399,0],[1399,1099],[0,1099]])
    trans = cv2.getPerspectiveTransform(start,np.float32(pixels))
    return cv2.warpPerspective(texture(2*room+int(wrist),style),trans,(lens.width,lens.height),
                               borderValue=(169,169,169))


@dataclass(frozen=True)
class Setup:
    rig: camera.Rig
    side: float
    wrist: float
    sensor: camera.Sensor
    pivot: float
    seed: int
    room: int


def draw(seed,room,wide=False):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    extra = float(wide)
    rig = camera.Rig(
        table_at=(u(.465-.02*extra,.545+.03*extra),u(-.063-.032*extra,.025+.03*extra),
                  u(.139-.01*extra,.175+.014*extra)),
        table_aim=(-1.,u(-.056,.056),u(-.132,-.062)),
        table_f=u(535.-38*extra,585.+35*extra),
        wrist_at=(u(-.012,.012),u(-.202,-.181),u(.036,.050)),
        wrist_aim=(u(-.059,.059),1.,u(.395-.05*extra,.536+.052*extra)),
        wrist_f=u(225.-11*extra,265.+8*extra))
    sensor = camera.Sensor(gain=u(.75,.99),quality=int(u(74.,95.)))
    return Setup(rig,np.deg2rad(u(-8.,8.)),np.deg2rad(u(-7.,7.)),sensor,
                 u(.082,.145),seed,room)


@dataclass(frozen=True)
class Arm:
    center: tuple = (0.,0.,0.)
    rotation: tuple = ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))


def geometry(scene,tilt,arm=Arm(),attached="grip"):
    """Rotate the tool about its grip. The gripper lens follows the gripper."""
    G = np.array(arm.rotation)
    R = G@pitch(tilt)
    center = np.array(arm.center)
    tool = camera.Frame(None,center+(R-G)@np.array([0.,scene.pivot,0.]),R)
    grip = camera.Frame(None,center,G)
    support = grip if attached=="grip" else tool
    side = roll(scene.rig.table(),scene.side)
    wrist = roll(scene.rig.wrist(support),scene.wrist)
    return (side,wrist),tool


def paint_disk(base,lens,frame,thickness):
    """The same circular disk with the two planes moved together or apart."""
    import cv2
    R,center = frame.rotation,frame.base
    ring = center+camera.PADDLE*camera.CIRCLE@R[:,:2].T
    top = lens.project(ring+.5*thickness*R[:,2])
    lower = lens.project(ring-.5*thickness*R[:,2])
    handle = lens.project(center+np.array([[0.,-.065,0.],[0.,-.19,0.]])@R.T)
    if handle is not None:
        cv2.line(base,*np.rint(handle).astype(np.int32),(87,117,143),16)
    rim = cv2.convexHull(np.rint(np.vstack((top,lower))).astype(np.int32))
    camera.polygon(base,rim,(17,21,185))
    camera.polygon(base,top,(26,26,28))


def image(scene,lens,tool,style,slant=0.,arm_pixels=None,thickness=.012):
    """Exact static exposure. The same image contributes to all eleven samples."""
    import cv2
    wrist = lens.width==480
    base = background(lens,scene.room,style,slant)
    if arm_pixels is not None and not wrist:
        base = arm_pixels(base,lens)
    if thickness==.012:
        camera.paint(base,lens,scene.rig,tool)
    else:
        paint_disk(base,lens,tool,thickness)
    frame = cv2.convertScaleAbs(base.astype(np.float32)*scene.sensor.gain)
    rng = np.random.default_rng(scene.seed+int(wrist))
    noise = rng.normal(0.,3.,base.shape[:2]).astype(np.int16)
    frame = cv2.add(frame,cv2.merge([noise]*3),dtype=cv2.CV_8U)
    frame = cv2.GaussianBlur(frame,(5,5),1.15)
    raw = cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE) if wrist else frame
    assert raw.shape==(480,640,3)
    ok,packet = cv2.imencode(".jpg",raw,[cv2.IMWRITE_JPEG_QUALITY,scene.sensor.quality])
    assert ok
    decoded = cv2.imdecode(packet,cv2.IMREAD_COLOR)
    return cv2.rotate(decoded,cv2.ROTATE_90_COUNTERCLOCKWISE) if wrist else decoded


def render(scene,tilt,style,slant=0.,arm=Arm(),attached="grip",arm_pixels=None,thickness=.012):
    lenses,tool = geometry(scene,tilt,arm,attached)
    return tuple(image(scene,lens,tool,style,slant,arm_pixels,thickness) for lens in lenses)
