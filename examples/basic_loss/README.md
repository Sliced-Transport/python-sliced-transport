# A distance as a training loss

Can a model learn a target distribution? With PyTorch, the sliced Wasserstein distance is a loss like any other. Here the parameters are the points themselves.

![Animation: points moving to a circle, and the loss](outputs/loss.gif)

The blue points start in the middle and move to the orange circle. The loss falls by a factor of more than 10,000.

## The key code

```python
import torch
import sliced_transport as st

generator = torch.Generator().manual_seed(0)             # one generator for the whole loop
angle = 2 * torch.pi * torch.rand(300, generator=generator)
target = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
x = (0.3 * torch.randn(300, 2, generator=generator)).requires_grad_()

optimizer = torch.optim.Adam([x], lr=0.02)
for step in range(201):
    optimizer.zero_grad()
    loss = st.sliced_cost(x, target, n_projections=50, rng=generator)
    loss.backward()
    optimizer.step()
```

## Good to know

- **`st.sliced_cost` is the squared distance**, without the root. It is a good default for training.
- **Pass a generator, not an integer.** The projections then change at every step. An integer would repeat the same ones.
- **For a model**, replace `x` by its output and give its parameters to the optimizer.

**Next:** [Train a generator of digits](../sw_generative/README.md), or [move 3D shapes](../gradient_flow/README.md).

## Run it

```bash
pip install matplotlib torch
cd examples/basic_loss
python loss.py            # a few seconds on a CPU
```

## Methods and papers

- **Sliced Wasserstein distance** (`st.sliced_cost`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
