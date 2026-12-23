"""CL711. Conditional image stress test using normalized public Desk 65 traces."""
import csv
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from time import process_time
import numpy as np
from .desk_cameras import Frame, Rig, Sensor, Stream, Flex, oscillator

ROOT = Path('artifacts/cl711_desk_cameras')
SOURCE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
MODES = ('fast', 'rigid', 'short', 'auto', 'moved')


def rows(name):
    text = subprocess.check_output(['git', 'show', SOURCE+name+'.csv'], text=True)
    return list(csv.DictReader(io.StringIO(text)))


def number(x):
    return float(x) if x else None


def ring():
    w, d = oscillator()
    mode = Flex(w, d, offset=1.)
    low = math.pi/w
    dip = 24.5*mode.advance(low, 0.)
    rise = 24.5*mode.advance(.096, 0.) - dip
    return dict(frequency_hz=w/(2*math.pi), decay_s=1/d, effective_delay_ms=260-1000*low,
                dip_px=dip, recovery_px=rise)


class Reconstructed:
    """Offline renderer only. Interpolate optical positions, never feed them to tracking."""
    def __init__(self, frames, readings):
        valid = [r for r in frames if r['gap_r']]
        self.t = np.array([float(r['frame_ms'])/1000-.040 for r in valid])
        self.gap = np.array([float(r['gap_r'])*.02 for r in valid])
        self.x = np.array([float(r['dx_r'])*.02 for r in valid])
        self.reads = np.array([float(r['read_ms'])/1000 for r in readings])
        self.heights = np.array([float(r['lift_mm'])/1000 for r in readings])
        self.angles = -np.deg2rad([sum(float(r['enc_'+axis+'_deg'])
                    for axis in ('shoulder', 'elbow', 'wrist')) for r in readings])
        self.mode = Flex(*oscillator())
        self.bend = [0.]
        for dt, dz in zip(np.diff(self.reads), np.diff(self.heights), strict=True):
            self.bend.append(self.mode.advance(dt, dz/dt))
        self.fingers = np.array([0., self.x[0], self.gap[0]])

    def __call__(self, t):
        y = np.interp(t, self.t, self.x)
        z = np.interp(t, self.t, self.gap)
        base = np.array([0., 0., np.interp(t, self.reads, self.heights)])
        angle = np.interp(t, self.reads, self.angles)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        j = np.searchsorted(self.t, t)
        absent = (t > self.t[-1]+.020 or
                  (0 < j < len(self.t) and self.t[j]-self.t[j-1] > .09))
        ball = None if absent else base+np.array([0., y, z])
        return Frame(ball, base, rotation, self.fingers, float(np.interp(t, self.reads, self.bend)))


def fixture(mode):
    rig, sensor = Rig(), Sensor()
    if mode == 'moved':
        rig = replace(rig, table_at=(.543, .014, .201), table_aim=(-1., .06, -.162),
                      table_f=510., wrist_at=(.011, -.175, .047), wrist_aim=(.08, 1., .32),
                      wrist_f=264.)
    elif mode == 'rigid':
        rig = replace(rig, pitch_gain=0., blade_gain=0., mount_gain=0.)
    elif mode == 'short':
        sensor = replace(sensor, shutter=0., samples=1)
    elif mode == 'auto':
        sensor = Sensor(shutter=.046, age=.060, gain=1.)
    elif mode != 'fast':
        raise ValueError(mode)
    return rig, sensor


def playback(mode, ident, frames, readings):
    rig, sensor = fixture(mode)
    seed = ident+71100
    rng = np.random.default_rng(seed)
    period = .048 if mode == 'auto' else .032
    table = Stream(rig, sensor, False, seed)
    hand = Stream(rig, sensor, True, seed+10)
    world = Reconstructed(frames, readings)
    observed = [(float(r['frame_ms'])/1000, float(r['read_ms'])/1000) for r in frames]
    if mode == 'auto':
        observed = [(x, math.ceil(30*(x+.009))/30)
                    for x in np.arange(observed[0][0], observed[-1][0]+.001, period)]
    start = observed[0][0]
    radius = []
    for k in range(5, 0, -1):
        # A synthesized pause, before the time span covered by Desk 65.
        sample = table.read(start-period*k, world)
        if sample['ball']:
            radius.append(sample['ball'][2])
    held = np.median(radius) if radius else None
    wrist_time = start + rng.uniform(-period, 0.) - period
    latest = None
    records = []
    for frame, read in observed:
        view = table.read(frame, world)
        while wrist_time+.001 <= read:
            latest = hand.read(wrist_time, world)
            wrist_time += period + rng.normal(0., .001)
        ball, face = view['ball'], view['face']
        ratio = ball[2]/held if ball and held else None
        gap = (face[1]-ball[1])/held if face and ball and held else None
        wrist = bool(latest and read-latest['stamp'] <= .068 and latest['ball'])
        records.append(dict(read=read, frame=frame, table=bool(ball), wrist=wrist,
                            face=bool(face), ratio=ratio, gap=gap))
    return records, held, max(abs(np.asarray(world.bend)))*1000


def metrics(attempts):
    records = [r for trial in attempts for r in trial]
    early = lambda r: 0 <= r['read'] < .15
    def ratios(sample):
        values = [r['ratio'] for r in sample if r['ratio'] is not None]
        return float(np.median(values)) if values else None
    coverage = {k: sum(r[k] for r in records)/len(records) for k in ('table','wrist','face')}
    initial = [trial[0]['gap'] for trial in attempts if trial[0]['gap'] is not None]
    intervals = np.concatenate([np.diff([r['frame'] for r in t]) for t in attempts])*1000
    return dict(frames=len(records), **coverage, radius_before=ratios(r for r in records if r['read']<0),
                radius_early=ratios(filter(early, records)),
                large=sum(any(early(r) and (r['ratio'] or 0.) > 1.45 for r in t) for t in attempts),
                initial=initial, period_ms=np.percentile(intervals, [50,95]).tolist(),
                read_age_ms=np.percentile([1000*(r['read']-r['frame']) for r in records], [50,95]).tolist(),
                early_wrist=sum(r['wrist'] for r in records if early(r))/sum(map(early, records)),
                late_wrist=sum(r['wrist'] for r in records if r['read']>=.45)/sum(r['read']>=.45 for r in records))


def main(mode):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    frames, readings = rows('optical'), rows('readings')
    groups, physical, held, bend = [], [], [], []
    for i in range(51, 59):
        view, q = [[r for r in source if int(r['id']) == i] for source in (frames, readings)]
        actual = [dict(read=float(r['read_ms'])/1000, frame=float(r['frame_ms'])/1000,
                       table=bool(r['ball_radius_ratio']), wrist=bool(int(r['wrist'])),
                       face=bool(int(r['face'])), ratio=number(r['ball_radius_ratio']), gap=number(r['gap_r']))
                  for r in view]
        assert all(r['frame'] <= r['read'] for r in actual)
        physical.append(actual)
        records, radius, peak = playback(mode, i, view, q)
        groups.append(records)
        held.append(radius)
        bend.append(peak)
    target, sim = metrics(physical), metrics(groups)
    checks = {k: abs(target[k]-sim[k])<=.10 for k in ('face','wrist','table')}
    checks.update(radius=sim['radius_early'] is not None and
                  abs(sim['radius_early']-target['radius_early']) <= .15,
                  large=abs(sim['large']-target['large']) <= 2)
    result = dict(mode=mode, target=target, observed=sim, checks=checks, passed=all(checks.values()),
                  effective_step=ring(), held_px=held, peak_mode_mm=bend, frames=groups)
    (ROOT/f'{mode}.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(mode, checks, sim, 'cpu', round(process_time()-begin, 3), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
