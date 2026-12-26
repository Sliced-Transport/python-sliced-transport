# Domain adaptation: use labels from another data set

Can a transport plan carry labels to a second data set, rotated, shifted and without labels? Each target point gets the label
of the source points that send it mass.

![Source with labels and target without labels, then the labels carried to the target](outputs/domains_40.png)

Blue: the source, with two classes. Vermillion: the target, turned by 40 degrees. Right: the classes from the average sliced
plan. The true target classes are only used to measure accuracy.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
labels = np.repeat([0, 1], 100)
source = rng.normal(0, 0.3, (200, 2)) + 2 * labels[:, None]
target = source[rng.permutation(200)] + [0.5, 0.3]                              # another cloud, without labels

_, P = st.sliced_regularized_ot(source, target, eps=0.5, rng=0, return_plan=True)     # or st.sliced_plan(...).to_dense()
votes = P.T @ np.eye(2)[labels]                                                 # mass that comes from each class
predicted = votes.argmax(1)
```

The snippet uses two random blobs. The results below are for rotated two moons.

## What we see

The *vote* is the one above. The *map* moves each source point to the average of its targets, and each target point takes the
label of the nearest moved point. Accuracy, mean of 5 seeds:

| method | vote, 20 deg | vote, 40 deg | vote, 60 deg | map, 20 deg | map, 40 deg | map, 60 deg |
|---|---|---|---|---|---|---|
| no transport (nearest source point) | 0.809 | 0.695 | 0.515 | 0.809 | 0.695 | 0.515 |
| exact plan | 0.952 | 0.852 | 0.728 | 0.952 | 0.852 | 0.728 |
| average sliced plan (no eps) | 0.983 | 0.987 | 0.864 | 0.977 | 0.983 | 0.975 |
| Sinkhorn, best eps* | 0.989 | 0.897 | 0.797 | 0.997 | 0.997 | 0.958 |
| SROT, best eps* | 0.993 | 0.985 | 0.854 | 0.997 | 0.997 | 0.980 |

*The best of six values of eps, chosen for each column **with the hidden target labels**, which are not known in practice. These
two rows are optimistic.

- **With the vote, SROT and the sliced plan are ahead of Sinkhorn**, by about 0.09 at 40 degrees and 0.06 at 60. With the map
  and a good eps, SROT and Sinkhorn are equal at 20 and 40 degrees, and close at 60, where the order depends on the seeds.
- **The choice of eps matters.** With the map at 60 degrees, Sinkhorn has 0.790 at eps = 0.1, 0.958 at eps = 1 and 0.860 at
  eps = 3. The average sliced plan has no eps.
- The exact plan is not the best: after a large rotation, the shortest matching sends the tip of one moon to the other.
- Sliced-regularized OT (SROT) goes from the exact plan (small eps) to the sliced plan (large eps), and Sinkhorn to the
  independent plan.

Accuracy of the vote against eps, then accuracy of the map against eps:

![Accuracy of the vote against the regularization](outputs/accuracy_vs_eps.png)

![Accuracy of the map against the regularization](outputs/accuracy_vs_eps_map1nn.png)

## Run it

```bash
pip install torch pot scikit-learn matplotlib
cd examples/domain_adaptation_2d
python domain_adaptation.py            # about 20 s on an RTX 3060
```

## Details

- Two moons of 300 points. The target is a new sample, rotated by 20, 40 or 60 degrees and shifted by (0.3, 0.4).
- The cost is the squared distance divided by its mean. eps is one of 0.01, 0.03, 0.1, 0.3, 1 and 3.
- `exact` and `sinkhorn` are from POT, `srot` is `st.sliced_regularized_ot`, and `sliced` is the mean sliced plan with L = 100.
- In the script and figures, the vote is called *label propagation* and the map *mapped 1-NN*.
- In `methods_<angle>.png`, the top row has the moved source points (blue) over the target, and the bottom row the predicted
  labels, with a cross for each error.

## Methods and papers

- **OT for domain adaptation**: N. Courty, R. Flamary, D. Tuia, A. Rakotomamonjy. [Optimal Transport for Domain Adaptation](https://arxiv.org/abs/1507.00504). IEEE Transactions on Pattern Analysis and Machine Intelligence 39(9), 2017.
- **Sliced plan** (`st.sliced_plan`): X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.
- **Sliced-regularized OT (SROT)** (`st.sliced_regularized_ot`): K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.
- **Sinkhorn, for comparison**: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.
