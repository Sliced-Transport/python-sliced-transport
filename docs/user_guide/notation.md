# Notation

All pages, notebooks and examples use the symbols below. The last column gives their name in the code.

## Measures and points

| Symbol | Meaning | In the code |
|---|---|---|
| $\mu = \sum_{i=1}^n a_i \delta_{x_i}$ | source measure: points $x_i \in \mathbb{R}^d$ with weights $a_i$ | `X` `(n, d)`, `a` `(n,)` |
| $\nu = \sum_{j=1}^m b_j \delta_{y_j}$ | target measure: points $y_j \in \mathbb{R}^d$ with weights $b_j$ | `Y` `(m, d)`, `b` `(m,)` |
| $M = \sum_i a_i = \sum_j b_j$ | total mass, 1 by default | |
| $\mathcal{N}(m, \Sigma)$ | Gaussian distribution | |
| $\mathbb{S}^{d-1}$, $\mathbb{S}^1$ | unit sphere of $\mathbb{R}^d$, and the circle, written $[0, 1)$ | |

## Projections

| Symbol | Meaning | In the code |
|---|---|---|
| $\theta_l$, $l = 1, \dots, L$ | projection parameter: a direction (unit vector) for the linear projection, and [another object](projections.md#the-function-and-the-parameter-of-each-projection) for the others | `theta` `(L, d)`, `n_projections` |
| $\sigma$ | slicing measure, the distribution of $\theta$: uniform on the sphere for the linear projection | `sampler` |
| $P_\theta$ | projection function, to the line or the circle: the inner product $P_\theta(x) = \langle \theta, x \rangle$ for the linear projection | `projection` |
| $P_\theta \sharp \mu$ | projected measure: the points $P_\theta(x_i)$ with the weights $a_i$ | |
| $u_i$, $v_j$ | points on the line or on the circle, such as $P_\theta(x_i)$ and $P_\theta(y_j)$ | `u`, `v` |
| $\Theta$ | matrix with the directions $\theta_1, \dots, \theta_L$ as rows | `theta` |

## Costs and distances

| Symbol | Meaning | In the code |
|---|---|---|
| $h$ | cost of a displacement on the line or the circle, $h(z) = \lvert z\rvert^p$ by default | `cost` or `p` |
| $c(x, y)$, $C$ | ground cost in the original space, and its matrix $C_{ij} = c(x_i, y_j)$ | `ground_cost` |
| $\mathrm{OT}_h$, $\mathrm{OT}_c$ | optimal transport cost, without a root | `.cost` |
| $\mathrm{W}_p$ | Wasserstein distance, with the root $1/p$ | |
| $\mathrm{SW}_p$ | sliced Wasserstein distance, with the root $1/p$ | `st.sliced_wasserstein` |
| $c_l$ | cost of projection $l$ | `costs` |
| $\omega_l$ | weight of projection $l$ in the average | `slice_weights` |
| $\tau$ | temperature of a softmax | `temperature`; `tau` in `expected_sliced_transport` is its inverse |

## Plans and duals

| Symbol | Meaning | In the code |
|---|---|---|
| $\pi$ | transport plan: $\pi_{ij}$ is the mass moved from $x_i$ to $y_j$ | `plan`, or `P` for the matrix |
| $\Pi(a, b)$ | plans with marginals $a$ and $b$ | |
| $\pi^l$ | plan of projection $l$ | `plan.slices[l]`, after `st.sliced_plan(..., return_slices=True)` |
| $(i_k, j_k, w_k)$, $k = 1, \dots, K$ | entries of a plan: the mass $w_k$ goes from $i_k$ to $j_k$ | `plan.i`, `plan.j`, `plan.w` |
| $T$ | transport map | `transform`, `plan.barycentric` |
| $f_i$, $g_j$ | dual potentials (prices) of $x_i$ and $y_j$ | `f`, `g` |
| $\varepsilon$, $\mathrm{KL}(\cdot \,\Vert\, \cdot)$ | entropic regularization, and Kullback-Leibler divergence | `eps` |

## Distribution functions

| Symbol | Meaning | In the code |
|---|---|---|
| $F_\mu$ | distribution function of a measure on the line, with values (levels) in $[0, M]$ | |
| $F_\mu^{-1}$ | its quantile function | `st.quantile` |
| $t$ | level | `t` |
| $u_{(i)}$ | $i$-th smallest of the $u_i$ | |
| $A_i = a_1 + \dots + a_i$ | cumulative weight after sorting | |
| $s$, $J(s)$ | cut of the circle, and the transport cost for this cut | `shift` |

A symbol that is used on one page only, such as the penalties of unbalanced transport, is defined on that page.
