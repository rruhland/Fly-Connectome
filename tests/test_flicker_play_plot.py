from xml.etree import ElementTree

from scripts.continual import flicker_play_plot as plot


def test_stop_figure_from_recorded_motor_trace():
    svg = plot.make()
    assert svg == (plot.ROOT / 'wrist.svg').read_text()
    assert ElementTree.fromstring(svg).tag == '{http://www.w3.org/2000/svg}svg'
