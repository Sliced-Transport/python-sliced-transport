# Color transfer

Give a photograph the colors of another one. This is transport between two clouds of 271,360 pixels in the RGB cube. Slicing
turns it into a sequence of sorts, called iterative distribution transfer (IDT).

![A photograph, the colors to use, and the result](outputs/minimal.png)

The right image has the content of the left one and the colors of the middle one.

## The key code

Each step of IDT picks three random orthogonal axes and matches the two images along each. `st.SliceMatchingMap` stores the
steps, so the map is learned on some pixels and applied to all:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.random((5000, 3)), rng.random((5000, 3)) ** 3                    # pixels of the two images

some_X, some_Y = rng.choice(X, 2000, replace=False), rng.choice(Y, 2000, replace=False)
idt = st.SliceMatchingMap(n_steps=40, rng=0).fit(some_X, some_Y)            # learn the map on some pixels
new_X = idt.transform(X)                                                    # move all the pixels

print(st.sliced_wasserstein(X, Y, rng=0), st.sliced_wasserstein(new_X, Y, rng=0))      # 0.262 -> 0.012
```

`minimal_color_transfer.py` runs this on the photographs with 10 steps, then a guided filter removes the grain of the sky.
`color_transfer.py` compares seven methods.

## What we see

- In the small script, the sliced distance between the colors falls from 0.1047 to 0.0051, and is 0.0142 after
  the smoothing. With other seeds it ends between 0.005 and 0.009. The map is fitted on 50,000 of the 271,360 pixels of each image.
- Learning the map on a subsample costs some accuracy. IDT on all pixels, with exact matches, gets closer (0.0011 against
  0.0025 in the comparison), but it leaves no map to apply to another image.
- Averaging the projections into one plan is fast, but the result looks washed out. Smoothing with a guided filter removes
  grain and artifacts, and the colors then fit less well ($\mathrm{SW}_2$ from 0.0011 to 0.0069).

## Run it

```bash
pip install torch pot pillow matplotlib
cd examples/color_transfer
python minimal_color_transfer.py       # the short version, about 12 s
python color_transfer.py               # the comparison, about 8 min on an RTX 3060 and a busy CPU
```

## Details

**Photos.** They are in `images/`, cropped and reduced to 424 x 640 pixels: `mountain.jpg` is [Stanton Mountain reflected in Lake McDonald](https://commons.wikimedia.org/wiki/File:Stanton_Mountain_reflected_in_Lake_McDonald.jpg) (Glacier National Park, U.S. National Park Service, public domain), and
`sunset.jpg` is [Sunset sky water](https://commons.wikimedia.org/wiki/File:Sunset_sky_water.jpg) (author unknown, [CC0](https://creativecommons.org/publicdomain/zero/1.0/)). Nothing is downloaded.

### The seven methods

- **IDT map**: 40 steps fitted on 50,000 random pixels per image, each 1D map stored as 256 quantiles, applied to all pixels.
- **IDT, all pixels**: 40 steps on all pixels with exact 1D matches. It stores no map for new pixels.
- **IDT, smoothed**: the change of color is then smoothed by a guided filter (guide = source luminance, r=4, eps = $10^{-3}$).
- **Gradient descent**: 60 SGD steps on `sliced_cost(Z, Y)` in the source colors Z, 32 projections per step.
- **Average sliced plan**: barycentric projection of the averaged sliced plan, L=500.
- **Exact OT** and **Sinkhorn** (`reg_e=0.02`): POT, fitted on 2000 random pixels per image and extended to all pixels.

### Results at full resolution (mountain -> sunset, seed 0)

$\mathrm{SW}_2$ to the target uses 1000 directions and all pixels. $\mathrm{W}_2$ is exact, on 2500 pixels, with a sampling
floor of 0.022. grad_err, the mean |change of the luminance gradient| x 255, measures artifacts and lost detail.

| method | $\mathrm{SW}_2$ | $\mathrm{W}_2$ | grad_err |
|---|---|---|---|
| source (no transfer) | 0.1057 | 0.2188 | - |
| IDT map | 0.0025 | 0.0248 | 4.51 |
| IDT, all pixels | 0.0011 | 0.0245 | 4.44 |
| IDT, smoothed | 0.0069 | 0.0322 | **2.36** |
| gradient descent | **0.0004** | **0.0232** | 3.92 |
| average sliced plan | 0.0748 | 0.1425 | 4.16 |
| exact OT, 2,000 pixels | 0.0131 | 0.0351 | 4.47 |
| Sinkhorn, 2,000 pixels | 0.0252 | 0.0612 | 3.21 |

- IDT on all pixels and gradient descent have the smallest $\mathrm{SW}_2$. The exact plan is limited by its 2000-pixel fit.
- The average sliced plan washes colors out: it averages each pixel's 1D matches, which mostly disagree in 3D. More projections
  do not help.
- On the GPU, IDT on all pixels is about 10 times faster than the exact plan on 2,000 pixels. On the CPU, the exact plan is
  faster.

## Methods and papers

- **Sliced plan** (`st.sliced_plan`): X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.
- **Iterative distribution transfer (IDT)** (`st.SliceMatchingMap`): F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.
- **Color transfer with sliced flows** (`st.sliced_cost`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.
- **Sinkhorn, for comparison**: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.

- **Guided filter**: K. He, J. Sun, X. Tang. [Guided Image Filtering](https://doi.org/10.1007/978-3-642-15549-9_1). ECCV 2010.
