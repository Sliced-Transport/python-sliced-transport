# SPDX-License-Identifier: MIT
r"""Convolution projections of images.

An image ``x`` with c channels is mapped to one number by a stack of
convolutions whose kernels are the random parameters of the projection (K. Nguyen,
N. Ho, "Revisiting Sliced Wasserstein on Images: From Vectorization to
Convolution", NeurIPS 2022, arXiv:2204.01188; definition numbers refer to it).
The stack is a list of :class:`ConvLayer`; :func:`conv_layers` gives the
designs of the paper for an image size.

Without an activation the stack is linear in the image, so it is applied as
one direction per projection: the kernels are composed by transposed convolutions
into ``w(theta)`` of the size of an image and the coordinate is
``<w(theta), x>``. No feature map is stored per image and projection.
"""

from __future__ import annotations

import numpy as np

from .._matrix import _unit
from ..backends import get_backend
from .base import _LineProjection

__all__ = ["ConvLayer", "Convolution", "conv_layers"]


def _pair(x, name):
    pair = tuple(int(v) for v in x) if isinstance(x, (tuple, list)) else (int(x), int(x))
    if len(pair) != 2 or min(pair) < 1:
        raise ValueError(f"{name} must be a positive int or a pair of them, got {x!r}")
    return pair


def _image_shape(shape):
    shape = tuple(int(v) for v in shape) if hasattr(shape, "__iter__") else (shape,)
    if len(shape) == 2:
        shape = (1,) + shape
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError(f"shape must be (channels, height, width) or (height, width), got {shape}")
    return shape


class ConvLayer:
    """One convolution of a :class:`Convolution` projection (no padding).

    Parameters
    ----------
    kernel : int, (int, int) or None
        Kernel height and width. None: the size of its input, which ends the
        stack with one number per output channel.
    stride, dilation : int or (int, int)
    channels : int
        Output channels; 1 for the last layer.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> layers = [st.projections.ConvLayer(3, stride=2, channels=2), st.projections.ConvLayer()]
    >>> P = st.projections.Convolution((1, 8, 8), layers)
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 10, 1, 8, 8))
    >>> round(float(st.sliced_wasserstein(X, Y, projection=P, rng=0)), 3)
    0.684
    """

    def __init__(self, kernel=None, *, stride=1, dilation=1, channels: int = 1):
        self.kernel = None if kernel is None else _pair(kernel, "kernel")
        self.stride = _pair(stride, "stride")
        self.dilation = _pair(dilation, "dilation")
        if kernel is None and self.dilation != (1, 1):
            raise ValueError("kernel=None covers its whole input and takes no dilation")
        self.channels = int(channels)
        if self.channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")

    def __repr__(self):
        return (f"ConvLayer({self.kernel}, stride={self.stride}, dilation={self.dilation}, "
                f"channels={self.channels})")


def conv_layers(shape, design: str = "stride") -> list:
    """Layers of the convolution slicers of Nguyen and Ho (2022) for images of a given size.

    Parameters
    ----------
    shape : (channels, height, width) or (height, width)
    design : {"stride", "dilation", "base"}
        How the image is halved while its sides are even:

        - ``"stride"`` (Definition 4): 2 x 2 kernels with stride 2;
        - ``"dilation"`` (Definition 5): 2 x 2 kernels with dilation half the side;
        - ``"base"`` (Definition 3): kernels of half the side plus one.

    Returns
    -------
    list of :class:`ConvLayer`

    Notes
    -----
    An odd side is first reduced by one with a kernel of size 2. When a side
    is odd again, or all sides are 1, the stack ends with a kernel of the
    remaining size. The paper treats square images; here sides of length 1
    are left alone and halving stops when either side is odd.

    >>> [layer.kernel for layer in conv_layers((3, 28, 28))]
    [(2, 2), (2, 2), (7, 7)]
    """
    if design not in ("stride", "dilation", "base"):
        raise ValueError(f"the design of the layers must be 'stride', 'dilation' or 'base', got {design!r}")
    _, h, w = _image_shape(shape)
    size, layers = (h, w), []
    if any(s > 1 and s % 2 for s in size):
        kernel = tuple(2 if s > 1 and s % 2 else 1 for s in size)
        layers.append(ConvLayer(kernel))
        size = tuple(s - k + 1 for s, k in zip(size, kernel))
    while max(size) > 1 and all(s == 1 or s % 2 == 0 for s in size):
        two = tuple(min(s, 2) for s in size)
        half = tuple(max(s // 2, 1) for s in size)
        if design == "stride":
            layers.append(ConvLayer(two, stride=two))
        elif design == "dilation":
            layers.append(ConvLayer(two, dilation=half))
        else:
            layers.append(ConvLayer(tuple(s - t + 1 for s, t in zip(size, half))))
        size = half
    return layers + [ConvLayer(size)]


class Convolution(_LineProjection):
    r"""Images -> line: a stack of convolutions with random kernels, for convolution sliced Wasserstein.

    The distances and plans take the images as they are, (n, c, h, w) or (n, h, w), with this projection; leading
    batch axes are allowed in the first case. Images flattened to rows also work when ``shape`` is given, and are what
    sketches, streams and ``cdf_sliced_wasserstein`` need.

    Parameters
    ----------
    shape : (channels, height, width) or (height, width), optional
        Size of one image. By default it is read from the images of each call.
    layers : {"stride", "dilation", "base"} or list of ConvLayer
        A design of :func:`conv_layers`, chosen from ``shape`` (default
        ``"stride"``, the cheapest one), or your own stack. A list may use any
        kernels, strides, dilations and numbers of channels as long as its
        output is a single number.
    activation : callable, optional
        Elementwise function applied after every layer but the last, written
        for the array library in use (e.g. ``torch.tanh``). None gives a
        linear projection.

    Notes
    -----
    theta is flat, (L, P): the concatenated kernels. Each filter (the kernel
    of one output channel) is uniform on the unit sphere, as in the paper;
    :meth:`unpack` and :meth:`pack` convert between theta and the list of
    kernels ``(L, channels_out, channels_in, k_h, k_w)``, so a custom law on
    kernels is ``theta = P.pack(kernels)``.

    The default design has far fewer parameters than a direction of the image
    space: 2 x 2 kernels only, plus the last one. With an activation the
    feature maps of all pairs (image, projection) are computed; use
    ``chunk_size`` to bound the memory.

    References
    ----------
    K. Nguyen, N. Ho. Revisiting Sliced Wasserstein on Images: From
    Vectorization to Convolution. NeurIPS 2022, arXiv:2204.01188.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 20, 3, 32, 32))
    >>> value = st.Sliced(st.projections.Convolution())(X, Y, rng=0)
    """

    def __init__(self, shape=None, layers="stride", *, activation=None) -> None:
        if activation is not None and (isinstance(activation, type) or not callable(activation)):
            raise TypeError(f"activation must be a function of an array, such as torch.relu, got {activation!r}")
        self.shape = None if shape is None else _image_shape(shape)
        self.design = layers if isinstance(layers, str) else "custom"
        self.activation = activation
        if shape is None:
            if isinstance(layers, str):
                conv_layers((1, 1), layers)
            self.layers = layers if isinstance(layers, str) else list(layers)
            return
        self.layers = conv_layers(self.shape, layers) if isinstance(layers, str) else list(layers)
        if not self.layers or not all(isinstance(layer, ConvLayer) for layer in self.layers):
            raise ValueError("layers must be a design name or a nonempty list of ConvLayer")
        c, *size = self.shape
        self._kernels, self._sizes = [], [(c, *size)]
        for i, layer in enumerate(self.layers):
            kernel = tuple(size) if layer.kernel is None else layer.kernel
            dilation = (1, 1) if layer.kernel is None else layer.dilation
            spare = [s - d * (k - 1) - 1 for s, k, d in zip(size, kernel, dilation)]
            if min(spare) < 0:
                raise ValueError(f"layer {i} ({layer!r}) does not fit its input of size {tuple(size)}")
            self._kernels.append((layer.channels, c, *kernel))
            c, size = layer.channels, [e // s + 1 for e, s in zip(spare, layer.stride)]
            self._sizes.append((c, *size))
        if self._sizes[-1] != (1, 1, 1):
            raise ValueError(f"the layers map an image {self.shape} to {self._sizes[-1]}, not to one number; end the "
                             "list with ConvLayer() (a kernel of the remaining size, one output channel)")

    def as_points(self, X, Y):
        """``(projection, X, Y)`` with the images as rows, and the projection for their size if it had none."""
        given = self.shape

        def rows(Z):
            size = tuple(Z.shape)
            signals = given is not None and len(size) == 3 and (1,) + size[1:] == given
            if given is not None and size and size[-1] == int(np.prod(given)) and size[-3:] != given and not signals:
                return Z, given
            if len(size) < 3:
                raise ValueError("images must have shape (n, channels, height, width) or (n, height, width), "
                                 f"got {size}")
            keep = 1 if len(size) == 3 else len(size) - 3
            shape = _image_shape(size[keep:])
            if given is not None and shape != given:
                raise ValueError(f"images must have size {given}, or be flattened to rows, got shape {size}")
            return Z.reshape(size[:keep] + (-1,)), shape

        (X, shape), (Y, other) = rows(X), rows(Y)
        if shape != other:
            raise ValueError(f"X and Y must hold images of the same size, got {shape} and {other}")
        bound = self if given is not None else Convolution(shape, self.layers, activation=self.activation)
        return bound, X, Y

    def _check_size(self):
        if self.shape is None:
            raise ValueError("give the size of the images: Convolution((channels, height, width))")

    def param_shape(self, D: int) -> tuple:
        """``(total number of kernel entries,)``."""
        self._check_size()
        if D != int(np.prod(self.shape)):
            raise ValueError(f"points must be flattened images of shape {self.shape} (length "
                             f"{int(np.prod(self.shape))}), got length {D}")
        return (sum(int(np.prod(k)) for k in self._kernels),)

    def draw(self, L, D, *, rng, like):
        """Kernels with independent filters, each uniform on its unit sphere, as flat theta."""
        nx = get_backend(like)
        g = nx.rng_normal(rng, (L,) + self.param_shape(D), like)
        return self.pack([_unit(nx, k.reshape(L, k.shape[1], -1)) for k in self.unpack(g)])

    def unpack(self, theta) -> list:
        """Kernels ``(L, channels_out, channels_in, k_h, k_w)`` of every layer from theta (L, P)."""
        self._check_size()
        out, col = [], 0
        for shape in self._kernels:
            size = int(np.prod(shape))
            out.append(theta[:, col:col + size].reshape((-1,) + shape))
            col += size
        return out

    @staticmethod
    def pack(kernels):
        """theta (L, P) from the list of kernels of every layer."""
        return get_backend(*kernels).concat([k.reshape(k.shape[0], -1) for k in kernels])

    def directions(self, theta):
        """Directions ``w(theta)`` (L, c h w) with coordinate ``<w, x>``; only without activation."""
        if self.activation is not None:
            raise ValueError("a projection with an activation is not linear")
        nx = get_backend(theta)
        kernels = self.unpack(theta)
        g = nx.full((theta.shape[0], 1, 1, 1), 1.0, theta)
        for i in reversed(range(len(self.layers))):
            g = nx.conv2d_transpose(g, kernels[i], self._sizes[i][1:], self.layers[i].stride, self._dilation(i))
        return g.reshape(g.shape[0], -1)

    def _dilation(self, i):
        return (1, 1) if self.layers[i].kernel is None else self.layers[i].dilation

    def _project(self, nx, X, theta):
        if self.activation is None:
            return nx.matmul(self.directions(theta), nx.matrix_transpose(X))
        L, lead, last = theta.shape[0], tuple(X.shape[:-1]), len(self.layers) - 1
        z = X.reshape((-1, 1) + self.shape)
        for i, k in enumerate(self.unpack(theta)):
            if i == 0:
                k = k.reshape((1, -1) + tuple(k.shape[2:]))
            z = nx.conv2d(z, k, self.layers[i].stride, self._dilation(i))
            z = z.reshape((-1, L) + self._sizes[i + 1])
            z = z if i == last else self.activation(z)
        return nx.matrix_transpose(z.reshape(lead + (L,)))

    def __repr__(self):
        layers = repr(self.design) if self.design != "custom" else repr(self.layers)
        act = "" if self.activation is None else f", activation={self.activation!r}"
        return f"Convolution({self.shape}, {layers}{act})"
