"""CL1796. Equivalence at pixels, observations, area gates and saved timing samples."""
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import side_fast as fast, side_fast_bench as bench
from scripts.continual import side_mix, side_mass


def inputs():
    rng = np.random.default_rng(1796)
    return rng.integers(0, 256, (5, 60, 100, 3), dtype=np.uint8)


def test_exact_staged_median_every_order():
    frames = inputs()
    order = np.array(list(permutations([0, 42, 83, 155, 255])), dtype=np.uint8)
    frames[:, :2, :60, 0] = order.T.reshape(5,2,60)
    frames[:, 3:5, :60, 1] = 255
    views = [(im, (42.,25.,9.)) for im in frames]
    before = frames.copy()
    bench.setup_equal(fast.calibration(views), side_mix.calibration(views))
    bench.setup_equal(fast.calibration(views[:2]), side_mix.calibration(views[:2]))
    assert np.array_equal(before, frames)


def test_mutable_camera_buffer_does_not_change_setup():
    frames = inputs()
    image = np.empty_like(frames[0])
    eye, reference = fast.Reader(), side_mass.Reader()
    mark = (34.,30.,15.)
    for i, frame in enumerate(frames):
        image[:] = frame
        for sensor in (eye,reference):
            assert sensor.read(2*i, image, None) is None
            assert sensor.read(2*i+1, image, mark) is None
        image[:] = 255
    bench.setup_equal(eye.setup, reference.setup)
    assert eye.pause == reference.pause
    assert eye.history == reference.history
    assert eye.read(10, image, None) == reference.read(10, image, None)
    with pytest.raises(ValueError):
        eye.read(9, image, mark)


def test_exact_projection_on_cropped_noncontiguous_images():
    pytest.importorskip('cv2')
    rng = np.random.default_rng(179600)
    image, background = rng.integers(0,256,(2,177,289,3),dtype=np.uint8)[:,1:120,2:280:2]
    bg = background.astype(np.float32)
    color = np.array([125.,125.,125.],dtype=np.float32)
    bg[0,:6] = [25.,125.,125.]
    bg[0,5] = [65.,125.,125.]
    image[0,:6] = [[39,125,125],[40,125,125],[56,157,125],
                   [56,156,125],[140,125,125],[125,125,125]]
    line, diff = color-bg, image-bg
    norm = (line*line).sum(2)
    fill = np.clip((line*diff).sum(2)/np.maximum(norm,1.),0.,1.)
    error = np.linalg.norm(diff-fill[:,:,None]*line,axis=2)
    keep = (norm>3600.) & (error<32.) & (fill>.14)
    actual, mask = fast._weights(image,bg,color)
    np.testing.assert_array_equal(actual, fill)
    np.testing.assert_array_equal(mask, keep)
    assert mask[0,:6].tolist() == [False,True,False,True,True,False]


@pytest.mark.parametrize('role', ('learn','color','flat'))
def test_no_approximation_at_object_or_crop_edges(role):
    pytest.importorskip('cv2')
    height, width = 220, 250
    base = np.full((height,width,3), 110., dtype=np.float32)
    image = base.astype(np.uint8)
    color = np.array([0.,165.,255.], dtype=np.float32)
    setup = (color, 15., base)
    for x,y in [(85,69),(16,38),(1,1),(242,189),(-120,-100)]:
        image[:] = 110
        image[max(y-24,0):max(y+25,0), max(x-7,0):max(x+8,0)] = color
        before = image.copy()
        old = side_mix.locate(image,setup,(x,y),role)
        assert old == fast.locate(image,setup,(x,y),role)
        np.testing.assert_array_equal(before, image)
        if x == 85:
            assert old and old['center'] == pytest.approx([x,y])


def test_two_passing_components_do_not_make_a_match():
    pytest.importorskip('cv2')
    image = np.zeros((150,150,3), dtype=np.uint8)
    color = np.array([15.,110.,240.],dtype=np.float32)
    setup = (color,12.,image.astype(np.float32))
    image[55:95,59:70] = color
    assert fast.locate(image,setup,[75,75]) == side_mix.locate(image,setup,[75,75]) is not None
    image[55:95,81:92] = color
    assert side_mix.locate(image,setup,[75,75]) is None
    assert fast.locate(image,setup,[75,75]) is None


def test_random_channel_noise_and_blurred_detections():
    pytest.importorskip('cv2')
    rng = np.random.default_rng(179601)
    for _ in range(20):
        base = rng.integers(0,256,(130,150,3),dtype=np.uint8).astype(np.float32)
        color = np.array([12.,107.,224.],dtype=np.float32)
        fill = rng.uniform(0,.05,(130,150,1))
        fill[40:90,65:83] = rng.uniform(.4,.9,(50,18,1))
        image = np.rint(base+fill*(color-base)).astype(np.uint8)
        setup = (color,13.,base)
        f = rng.uniform((70,60),(78,70))
        assert fast.locate(image,setup,f) == side_mix.locate(image,setup,f)


def test_recheck_original_gates_and_trajectory_hashes():
    data = load(bench.ROOT/'comparison.json.gz')
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k,v in data['pins'].items())
    assert [d['index'] for d in data['scenes']] == list(bench.replay.IDS)
    for scene in data['scenes']:
        assert len(scene['probes']) == 15
        for row in scene['history']+scene['probes']:
            assert bench.replay.same(row['prior'],row['fast']) <= 1.e-9
            if 'stamp' in row:
                assert bench.replay.same(row['gates'],row['second_gates']) <= 1.e-9
            else:
                assert bench.replay.same(row['prior_gates'],row['fast_gates']) <= 1.e-9
                if row['slot'] == 1 and row['kind'] == 'genuine' and scene['index']<24:
                    assert row['fast_gates']['moving'] is not None


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_timing_percentiles_include_all_samples():
    for path in bench.ROOT.glob('timing*.json.gz'):
        obj = load(path)
        assert obj['comparison'] == sha256((bench.ROOT/'comparison.json.gz').read_bytes()).hexdigest()
        assert obj['summary'] == bench.stats(obj['timings'])
        for key,n in (('read',1200),('lookup',1200),('setup',72)):
            for mode in ('prior','fast'):
                assert obj['summary']['overall'][key][mode]['wall']['n'] == n


def test_report_is_reconstructed():
    from scripts.continual import side_fast_report
    assert side_fast_report.report() == (bench.ROOT/'TIMING.md').read_text()
