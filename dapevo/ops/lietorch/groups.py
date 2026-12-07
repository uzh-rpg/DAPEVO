"""The SE3 group class. From lietorch.

A group element stores its Euclidean embedding in `data`; every operation goes
through `apply_op`, which broadcasts the inputs and calls the CUDA backend.
"""

import numpy as np
import torch

from .broadcasting import broadcast_inputs

# group operations implemented in cuda
from .group_ops import Act3, Act4, AdjT, Exp, Inv, Log, Mul


class LieGroup:
    """Base class for a batched Lie group element. Subclasses set `group_id`,
    `manifold_dim`, `embedded_dim` and `id_elem`."""

    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return "{}: size={}, device={}, dtype={}".format(
            self.group_name, self.shape, self.device, self.dtype
        )

    @property
    def shape(self):
        return self.data.shape[:-1]

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.data.dtype

    @classmethod
    def Identity(cls, *batch_shape, **kwargs):
        """Construct identity element with batch shape"""

        if isinstance(batch_shape[0], tuple):
            batch_shape = batch_shape[0]

        elif isinstance(batch_shape[0], list):
            batch_shape = tuple(batch_shape[0])

        numel = np.prod(batch_shape)
        data = cls.id_elem.reshape(1, -1)

        if "device" in kwargs:
            data = data.to(kwargs["device"])

        if "dtype" in kwargs:
            data = data.type(kwargs["dtype"])

        data = data.repeat(numel, 1)
        return cls(data).view(batch_shape)

    @classmethod
    def IdentityLike(cls, G):
        return cls.Identity(G.shape, device=G.data.device, dtype=G.data.dtype)

    @classmethod
    def apply_op(cls, op, x, y=None):
        """Apply group operator"""
        inputs, out_shape = broadcast_inputs(x, y)

        data = op.apply(cls.group_id, *inputs)
        return data.view(out_shape + (-1,))

    @classmethod
    def exp(cls, x):
        """exponential map: x -> X"""
        return cls(cls.apply_op(Exp, x))

    def log(self):
        """logarithm map"""
        return self.apply_op(Log, self.data)

    def inv(self):
        """group inverse"""
        return self.__class__(self.apply_op(Inv, self.data))

    def mul(self, other):
        """group multiplication"""
        return self.__class__(self.apply_op(Mul, self.data, other.data))

    def retr(self, a):
        """retraction: Exp(a) * X"""
        dX = self.__class__.apply_op(Exp, a)
        return self.__class__(self.apply_op(Mul, dX, self.data))

    def adjT(self, a):
        """transposed adjoint operator: b = a * A(X)"""
        return self.apply_op(AdjT, self.data, a)

    def act(self, p):
        """action on a point cloud"""

        # action on point
        if p.shape[-1] == 3:
            return self.apply_op(Act3, self.data, p)

        # action on homogeneous point
        elif p.shape[-1] == 4:
            return self.apply_op(Act4, self.data, p)

    def matrix(self):
        """convert element to 4x4 matrix"""
        I = torch.eye(4, dtype=self.dtype, device=self.device)
        I = I.view([1] * (len(self.data.shape) - 1) + [4, 4])
        return self.__class__(self.data[..., None, :]).act(I).transpose(-1, -2)

    def detach(self):
        return self.__class__(self.data.detach())

    def view(self, dims):
        data_reshaped = self.data.view(dims + (self.embedded_dim,))
        return self.__class__(data_reshaped)

    def __mul__(self, other):
        # group multiplication

        if isinstance(other, LieGroup):
            return self.mul(other)

        # action on point
        elif isinstance(other, torch.Tensor):
            return self.act(other)

    def __getitem__(self, index):
        return self.__class__(self.data[index])

    def __setitem__(self, index, item):
        self.data[index] = item.data


class SE3(LieGroup):
    group_name = "SE3"
    group_id = 3
    manifold_dim = 6
    embedded_dim = 7

    # translation, unit quaternion
    id_elem = torch.as_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    def __init__(self, data):
        super(SE3, self).__init__(data)

    def scale(self, s):
        t, q = self.data.split([3, 4], -1)
        t = t * s.unsqueeze(-1)
        return SE3(torch.cat([t, q], dim=-1))


def stack(group_list, dim):
    """Stack groups along a new dimension"""
    data = torch.stack([X.data for X in group_list], dim=dim)
    return group_list[0].__class__(data)
