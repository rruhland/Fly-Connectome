# Check saved paddle views

This tool only reads local images. It has no camera, arm or network interface. Use a Python 3.10+ environment with NumPy and OpenCV. After extracting the archive, open a terminal in the folder containing this file. Try the simulated pictures first.

```sh
python -m pip install numpy opencv-python-headless
python -m scripts.continual.still_check example/side example/wrist
```

For your own pictures, replace those two paths with separate folders. Use five distinct stationary pictures per camera with an empty paddle, before the ball or hand enters. Only the first five supported files per folder in filename order are read. Use raw landscape 640 × 480 images in JPEG, PNG or BMP format. Keep the black face and red rim visible. Leave the wrist sensor in its saved orientation. The reader rotates it left once, following the edge-grip mounting.

Repeated pictures, an incomplete detection or over three pixels of center movement in either view suppress the estimate. An unusual view means the combined shape is far from the examples used to train the model. A small disagreement can also accompany a wrong answer. Clocks, camera movement and the actual mount cannot be verified from these photographs. Apparent tilt is an experimental prediction in simulation coordinates. Never apply it as a physical correction or use it to authorize motion or a drop.
