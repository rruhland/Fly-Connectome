# CL713 · The simulated detector can now reproduce early size errors

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/sensor_residual.py) · [Results](results.json) · [Image source](../cl711_desk_cameras/README.md)

Using Desk 65 activations 51–54, associate 110 paired radius errors with motion, height, displacement and apparent scale measured in the synthetic view. For each later simulated sample take five neighbors, weighted inversely by squared distance plus 0.04, and apply their average log scale error. Keep the raw center and leave missing marks missing. Only the simulator uses this model.

On 55–58 the early mean absolute error in held-radius units was 0.117 vs 0.371 raw, 0.165 constant and 0.196 reversed correspondence. All 20 early samples were available. Three of four attempts improved vs each fitted alternative and all four vs raw. Each gain remained positive after omitting the best trial. Large marks occurred on four attempts vs three real and zero raw. No large marks before activation. Later mean error 0.121 was similar to reversed correspondence 0.118. Twelve of the 106 test samples lacked usable simulated features.

**Keep the radius error layer as a development stress.** The actual images still differ. Both split halves have been examined during development. The fitted effect uses a reconstruction of the measured trajectory and needs a check on independent motion. The wrist probability estimate failed with 0.183 mean squared error vs 0.180 constant. Do not model wrist loss with this fit. Wrist geometry, occlusion and timing remain priorities. No physical controller changes or contact result.

Run `python -m scripts.continual.sensor_residual` with the CL711 records and the pinned Git object. No OpenCV or raw recordings required for this analysis.
