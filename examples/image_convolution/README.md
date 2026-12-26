# Convolution projections for images

Convolution projections use a few small random kernels, 37 numbers for a color image of 128 x 128 pixels, instead of a
direction of 49,152 numbers. As a loss, they are faster and come closer to the target here.

![Size of a usual projection and of a convolution projection, and time of a loss](outputs/convolution_slices.png)

Left: every number of a projection is one cell. Right: time of one loss against image size.

![Noise images moved towards photographs with three losses](outputs/image_flow.png)

Noise images follow each loss for 7.4 seconds towards patches of photographs. $\mathrm{W}_2$ is the exact distance to the patches. All results
are still noisy.

## The key code

```python
import torch
import sliced_transport as st

X = torch.rand(32, 3, 64, 64, requires_grad=True)       # images: (n, channels, height, width), not flattened
Y = torch.rand(32, 3, 64, 64) ** 2

loss = st.convolution_sliced_wasserstein(X, Y, n_projections=100) ** 2      # new projections at every call
loss.backward()
```

## What we see

- With the best rate for each loss, convolution projections come closer. $\mathrm{W}_2$ starts at 24.3 and falls to:

| loss | after 1,500 steps | after 7.4 s |
|---|---|---|
| linear | 11.7 | 12.2 (1,050 steps) |
| convolution, stride | 9.5 | 9.5 (1,500 steps) |
| convolution, dilation | 10.0 | 10.2 (1,400 steps) |

- The best of six rates is 0.02 for all three. The rate matters more than the loss: with 0.0025 or 0.08, every loss ends above
  15 after 1,500 steps. This is one setting, with small patches and one seed.
- The convolution loss is faster at every size, from about 2.5 to 14 times:

| image size | numbers per projection, linear / convolution | milliseconds, linear / convolution |
|---|---|---|
| 32 | 3,072 / 29 | 9.1 / 3.7 |
| 64 | 12,288 / 33 | 28 / 4.2 |
| 128 | 49,152 / 37 | 114 / 8.1 |

## Run it

```bash
pip install torch pot scikit-learn matplotlib
cd examples/image_convolution
python convolution.py            # about 3 min on a GPU
```

## Details

- Times: loss of 32 color images with 500 projections, on an RTX 3060.
- Flow: 64 patches of 32 x 32 pixels, up to 1,500 steps of Adam, 100 new projections per step. The equal time is what the
  fastest loss needs for 1,500 steps.

## Methods and papers

- **Convolution sliced Wasserstein** (`st.convolution_sliced_wasserstein`): K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.

## Photo credits

The photos are `china.jpg` by [danielbuechele](https://www.flickr.com/photos/danielbuechele/6061409035/) and `flower.jpg` by
[vultilion](https://www.flickr.com/photos/vultilion/6056698931/), under [CC BY
2.0](https://creativecommons.org/licenses/by/2.0/). They are included in scikit-learn. The figures show modified versions.
