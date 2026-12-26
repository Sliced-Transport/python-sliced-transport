# A generator trained with one loss

The sliced Wasserstein distance alone trains a generative model, without a second network: it compares a batch of images made
from noise with a batch of real images.

![Real digits and generated digits](outputs/samples.png)

Left: real digits, 8 x 8 pixels. Right: images made from noise after 3,000 training steps.

## The key code

```python
import torch
import sliced_transport as st

generator = torch.nn.Sequential(torch.nn.Linear(16, 256), torch.nn.ReLU(), torch.nn.Linear(256, 64), torch.nn.Sigmoid())
optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
images = torch.rand(1000, 64)                                     # replace with your images, flattened

for step in range(200):
    real = images[torch.randint(len(images), (256,))]
    fake = generator(torch.randn(256, 16))
    loss = st.sliced_cost(fake, real, n_projections=256)          # squared distance, new projections at each step
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

`sw_generative.py` does this on the digits, with a second hidden layer and 3,000 steps.

## What we see

![Generated digits during the training, and the loss](outputs/training.png)

- **The digits appear from noise.** Each picture shows the images made from the same 16 noise vectors. The strokes are
  there after 100 steps, and they become cleaner until the end. Most images are readable digits, and some are not.
- **The loss is the squared distance between two batches**, so its value shows the progress: from 0.17 to 0.002. Two batches of
  real digits give 0.0015. It changes from step to step because the batches and the projections are new.

## Run it

```bash
pip install torch scikit-learn matplotlib
cd examples/sw_generative
python sw_generative.py            # about 40 s on a GPU
python sw_generative.py --quick    # small smoke test, writes outputs/quick/
python -m pytest -q
```

## Details

- **Data.** The 1,797 digits of scikit-learn, 8 x 8 pixels with values in [0, 1], as points of $\mathbb{R}^{64}$.
- **Generator.** Noise of dimension 16, two hidden layers of 256 units, and a sigmoid.
- **Training.** Batches of 256, 256 new projections per step, Adam with learning rate $10^{-3}$.

## Methods and papers

- **Sliced Wasserstein generator** (`st.sliced_cost`): I. Deshpande, Z. Zhang, A. Schwing. [Generative Modeling Using the Sliced Wasserstein Distance](https://arxiv.org/abs/1803.11188). CVPR 2018.
