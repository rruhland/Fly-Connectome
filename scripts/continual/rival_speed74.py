"""Optional exact, worker-local reuse on one unchanged TT2260 practice court.

All integrations, legal decisions, camera tracking and policy steps still run.
Nothing is loaded from disk or shared between court instances.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from copy import deepcopy
import ctypes as ct
import pickle
from unittest.mock import patch

import numpy as np


class Images:
    """Lossless LZ4 blocks, bounded by compressed payload bytes, in memory only."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.cache = OrderedDict()
        lib = ct.CDLL("liblz4.so.1")
        self.compress = lib.LZ4_compress_default
        self.decompress = lib.LZ4_decompress_safe
        for fn in (self.compress, self.decompress):
            fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int)
            fn.restype = ct.c_int

    def put(self, key, rgb):
        if rgb.dtype != np.uint8 or not 0 < rgb.size < 1 << 28:
            raise ValueError("expected an RGB byte buffer")
        src = np.ascontiguousarray(rgb)
        out = ct.create_string_buffer(src.size + src.size//255 + 16)
        n = self.compress(src.ctypes.data, out, src.size, len(out))
        if n <= 0:
            raise ValueError("LZ4 compression failed")
        if key in self.cache:
            self.size -= len(self.cache.pop(key)[1])
        self.cache[key] = src.shape, out[:n]
        self.size += n
        while self.size > self.capacity:
            self.size -= len(self.cache.popitem(last=False)[1][1])

    def get(self, key):
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        shape, data = self.cache[key]
        rgb = np.empty(shape, dtype=np.uint8)
        n = self.decompress(data, rgb.ctypes.data, len(data), rgb.size)
        if n != rgb.size:
            raise ValueError("unexpected LZ4 output size")
        return rgb


def snapshot(value):
    """An equality key retaining array dtype, shape and original float bits. Never unpickled."""
    return pickle.dumps(value, protocol=5)


def plan_key(p, target, position, velocity, now, short_ball):
    # The opponent only. The near player never receives this key or its state.
    a = p.arena
    return snapshot((target, position, velocity, now, short_ball, a.ball, a.velocity, a.spin,
                     a._received_bounce, a.table_half_length, a.table_half_width, a.card,
                     a.crossings, a.events, p.requests[-1], p.target, p.guard_table,
                     p.verify_approach, p.flight.drag, p.flight.lift))


def impacts(impact, counts, *, limit=16):
    """Small cache for batched impact solves in fallback searches outside _plan."""
    store = OrderedDict()
    original = impact.solve

    def solve(incoming, normal, velocity):
        key = snapshot((incoming, normal, velocity, impact.dt, impact.half_thickness))
        if key in store:
            counts["impact_hit"] += 1
            store.move_to_end(key)
            return deepcopy(store[key])
        counts["impact_miss"] += 1
        result = original(incoming, normal, velocity)
        store[key] = deepcopy(result)
        if len(store) > limit:
            store.popitem(last=False)
        return result
    return solve


def plans(p, guard, counts, *, limit=512):
    store = OrderedDict()
    original, solve = p._plan, p.impact.solve

    def plan(target, position, velocity, now, *, short_ball=False):
        key = plan_key(p, target, position, velocity, now, short_ball)
        if key in store:
            counts["plan_hit"] += 1
            store.move_to_end(key)
            result, req, new_target, qualified, checked, candidates, blocks = deepcopy(store[key])
            if new_target is not None:
                p.target = new_target
            if qualified is not None:
                p.qualified = qualified
            # TT1850 and TT2057 track the request by object identity.
            p.requests[-1].clear()
            p.requests[-1].update(req)
            guard.checked += checked
            guard.candidates += candidates
            guard.blocks.extend(blocks)
            return result
        counts["plan_miss"] += 1
        n, m, k = guard.checked, guard.candidates, len(guard.blocks)
        old_target, old_qualified = p.target, p.qualified
        with patch.object(p.impact, "solve", solve):
            result = original(target, position, velocity, now, short_ball=short_ball)
        new_target = p.target if p.target is not old_target else None
        qualified = p.qualified if p.qualified is not old_qualified else None
        store[key] = deepcopy((result, p.requests[-1], new_target, qualified,
                               guard.checked-n, guard.candidates-m, guard.blocks[k:]))
        if len(store) > limit:
            store.popitem(last=False)
        return result
    return plan


def pixels_key(a, region):
    """Only for one fixed renderer and its unchanged model, lenses and background."""
    d = a.data
    return (region, d.time, d.qpos.tobytes(), d.qvel.tobytes(), d.mocap_pos.tobytes(),
            d.mocap_quat.tobytes(), d.eq_active.tobytes(), a.model.geom_rgba.tobytes())


def scene_key(scene, boxes):
    """Unrounded arguments for the TT546 raster after its existing visibility test.

    Excludes camdist and transparent, which the draw itself computes. Include all
    objects in submission order, even objects that turn out to be occluded.
    """
    if scene.enabletransform or scene.nflex or scene.nskin or scene.framewidth:
        raise ValueError("unsupported camera scene")
    geoms = tuple((g.type, g.dataid, g.objtype, g.objid, g.category, g.matid, g.texid,
                   g.texuniform, g.texcoord, g.segid, g.size.tobytes(), g.pos.tobytes(),
                   g.mat.tobytes(), g.rgba.tobytes(), g.emission, g.specular, g.shininess,
                   g.reflectance, g.texrepeat.tobytes(), g.label, g.modelrbound)
                  for g in scene.geoms[:scene.ngeom])
    lights = tuple((l.id, l.pos.tobytes(), l.dir.tobytes(), l.type, l.texid, l.attenuation.tobytes(),
                    l.cutoff, l.exponent, l.ambient.tobytes(), l.diffuse.tobytes(), l.specular.tobytes(),
                    l.headlight, l.castshadow, l.bulbradius, l.intensity, l.range, l.softness)
                   for l in scene.lights[:scene.nlight])
    cameras = tuple((c.pos.tobytes(), c.forward.tobytes(), c.up.tobytes(), c.frustum_bottom,
                     c.frustum_center, c.frustum_far, c.frustum_near, c.frustum_top,
                     c.frustum_width, c.orthographic) for c in scene.camera)
    return snapshot((boxes, scene.flags.tobytes(), int(scene.stereo), geoms, lights, cameras))


def cropped(cam, regions, images, counts, mujoco, roi):
    """Same TT546 crop and culling. Only the draw and readback may be shared."""
    wide = cam.wide
    r = wide.renderer
    wide._prepare(mujoco.mjtCatBit.mjCAT_DYNAMIC)
    r._gl_context.make_current()
    scene = r.scene
    first = scene.geoms[0]
    submitted = scene.ngeom
    boxes = np.asarray([(x+eye*384, 288-y-h, w, h) for eye, (x, y, w, h) in enumerate(regions)],
                       dtype=np.int32)
    if boxes.shape != (2, 4) or any(w != roi.WIDTH or h != roi.HEIGHT
                                    or not 0 <= x <= 384-w or not 0 <= y <= 288-h
                                    for x, y, w, h in regions):
        raise ValueError("unsupported ROI layout")
    removed = cam.native.roi_cull(first.pos.ctypes.data, scene.camera[0].pos.ctypes.data,
        scene.camera[1].pos.ctypes.data, submitted, first.type, first.objid, boxes.ctypes.data,
        384, 288, wide.arena.model._address) if submitted else 0
    if not 0 <= removed <= submitted:
        raise ValueError("invalid geometry compaction")
    scene.ngeom -= removed
    cam.count["submitted_geoms"] += submitted
    cam.count["culled_geoms"] += removed
    key = scene_key(scene, boxes)
    rgb = images.get(key)
    if rgb is None:
        counts["roi_miss"] += 1
        cam.native.roi_begin(boxes.ctypes.data)
        try:
            mujoco.mjr_render(r._rect, scene, r._mjr_context)
        finally:
            active = cam.native.roi_end()
        if not active:
            raise ValueError("stencil disabled")
        rgb = np.empty_like(wide.background)
        cam.native.roi_read(768, 288, roi.WIDTH*roi.HEIGHT, boxes.ctypes.data,
                            cam.color.ctypes.data, cam.depth.ctypes.data, wide.background.ctypes.data,
                            wide.background_depth.ctypes.data, rgb.ctypes.data)
        images.put(key, rgb)
    else:
        counts["roi_hit"] += 1
    return wide._split(rgb[::-1])


@contextmanager
def enabled(env, capture, *, image_mib=384):
    """Install around repeated launch() calls in one dedicated CL2063-style court."""
    import mujoco
    from scripts.experimental import tt1180_switch_partner as switch
    from scripts.experimental import tt1220_clamp_guard as fixture
    from scripts.experimental import tt546_public_roi as roi
    from scripts.experimental import tt25_reference_receiver as body
    a, res = env[:2]
    wide, p = res[0], a.partner
    guard = getattr(p.flight._window, "__self__", None)
    if (mujoco.__version__ != "3.17.0" or type(p) is not switch.Partner
            or type(guard) is not fixture.Guard or type(wide) is not roi.PackedStereo
            or not wide.hardware or not wide.compatible_context()
            or wide.arena is not a or not 1 <= image_mib <= 4096):
        raise RuntimeError("requires the reviewed single TT2260 court and TT546 camera")
    images = Images(image_mib << 20)
    counts = Counter()
    full = wide.capture

    def partial(cam, regions):
        if cam.wide is not wide:
            raise RuntimeError("another camera in the same process")
        return cropped(cam, regions, images, counts, mujoco, roi)

    def packed():
        key = pixels_key(a, "wide")
        rgb = images.get(key)
        if rgb is None:
            counts["wide_miss"] += 1
            result = full()
            rgb = np.concatenate((result["left"][::-1], result["right"][::-1]), axis=1)
            images.put(key, np.bitwise_xor(rgb, wide.background))
            return result
        counts["wide_hit"] += 1
        wide._prepare(mujoco.mjtCatBit.mjCAT_DYNAMIC)
        wide.renderer._gl_context.make_current()
        np.bitwise_xor(rgb, wide.background, out=rgb)
        return wide._split(rgb[::-1])

    def overhead():
        key = pixels_key(a, "overhead")
        rgb = images.get(key)
        if rgb is None:
            counts["overhead_miss"] += 1
            rgb = capture()
            images.put(key, rgb)
        else:
            counts["overhead_hit"] += 1
            a._color_roles()
            mujoco.mj_kinematics(a.model, a.data)
            mujoco.mj_camlight(a.model, a.data)
        return rgb

    # Exactly the same operand order as np.cross on two length-three vectors.
    # Avoid its repeated axis normalization in the 480 Hz active loop.
    def air(self):
        super(body.ReferenceReceiver, self)._aerodynamics()
        v = self.velocity
        x, y, z = v
        u, w, r = self.spin
        cross = np.array([w*z-r*y, r*x-u*z, u*y-w*x])
        self.data.xfrc_applied[self._ball_body, :3] += body.BALL_MASS * (
            -self.delta_drag * np.linalg.norm(v) * v + self.delta_lift * cross
        )

    with (patch.object(p, "_plan", plans(p, guard, counts)),
          patch.object(p.impact, "solve", impacts(p.impact, counts)),
          patch.object(roi.Camera, "crop", partial), patch.object(wide, "capture", packed),
          patch.object(body.ReferenceReceiver, "_aerodynamics", air)):
        yield overhead, counts
    counts["image_bytes"] = images.size
    counts["image_entries"] = len(images.cache)
