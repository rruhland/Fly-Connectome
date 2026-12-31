"""CL1996. Single public opponent camera window, centered at the top of CL1962."""
from contextlib import contextmanager
import numpy as np

SIZE = 192
LEFT = (640-SIZE)//2


def inclination(rgb):
    """CL1962 silhouette coordinates, requiring a single intact candidate."""
    import cv2
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 192 by 192 RGB window")
    gray = cv2.inRange(rgb, (19, 19, 19), (92, 97, 110))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gray, connectivity=8)
    result = None
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if w < 20 or w > 76 or h < 3 or h > w+5 or area < 35:
            continue
        tile = labels[y:y+h, x:x+w] == i
        col = np.arange(w, dtype=float)-.5*(w-1)
        ix = (np.abs(col) > .22*w) & (np.abs(col) < .48*w) & np.any(tile, axis=0)
        if np.count_nonzero(ix) < 10 or abs(np.mean(col[ix])) > .15*w:
            continue
        if x == 0 or y == 0 or x+w == SIZE or y+h == SIZE or result is not None:
            return None
        low = np.argmax(tile, axis=0)
        high = (h-1)-np.argmax(tile[::-1], axis=0)
        thickness = high[ix]-low[ix]+1.
        center = .5*(high[ix]+low[ix])+y
        shape = np.column_stack((np.ones(sum(ix)), col[ix]))
        mid, slope = np.linalg.lstsq(shape, center, rcond=None)[0]
        deviation = np.sqrt(np.mean((center-mid-slope*col[ix])**2))
        result = (LEFT+x+.5*(w-1), float(mid), float(slope), w,
                  float(np.mean(thickness)), float(deviation), area)
    return result


def window(eye):
    """Keep the upper 192/480 of the original frustum and its horizontal center."""
    eye.frustum_bottom = eye.frustum_top-(eye.frustum_top-eye.frustum_bottom)*(SIZE/480.)
    if eye.frustum_width > 0:
        eye.frustum_width *= SIZE/640.


@contextmanager
def lens(arena, *, multisample=True):
    """Render directly into a small framebuffer. Only the renderer sees the court."""
    import mujoco
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0., 1.15, 1.05]
    camera.azimuth, camera.distance, camera.elevation = 90., 2.15, -89.999
    model = arena.model
    size, quality = model.vis.global_, model.vis.quality
    old = size.offwidth, size.offheight, quality.offsamples
    try:
        size.offwidth = size.offheight = SIZE
        if not multisample:
            quality.offsamples = 0
        renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
    finally:
        size.offwidth, size.offheight, quality.offsamples = old
    with renderer:
        conf = renderer._mjr_context
        if (conf.offWidth, conf.offHeight) != (SIZE, SIZE) or bool(conf.offSamples) != multisample:
            raise ValueError("Unexpected framebuffer format")

        def capture():
            arena._color_roles()
            mujoco.mj_kinematics(model, arena.data)
            mujoco.mj_camlight(model, arena.data)
            renderer.update_scene(arena.data, camera=camera)
            for eye in renderer.scene.camera:
                window(eye)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            return renderer.render()

        capture.samples = int(conf.offSamples)
        yield capture
