"""Repeat the entire panel with the secondary contrast test."""
from . import isolation119_contrast as contrast, isolation119_play as active
from . import isolation119_scenes as scenes, isolation119_trials as trials


def main():
    import cv2
    cv2.setNumThreads(1)
    test = contrast.Observer
    trials.write("contrast-controls", trials.controls(test))
    _, weights, _, params = active.earlier.materials()
    for i in active.earlier.ROOMS:
        active.room(i, params, weights, test, "contrast-")
    trials.write("contrast-varied", scenes.varied(test))


if __name__ == "__main__":
    main()
