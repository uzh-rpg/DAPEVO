"""Autograd wrappers around the CUDA group operators. From lietorch.

Each class binds a forward/backward pair exported by `dapevo.lietorch_backends`;
the group is selected at call time by `group_id` (see `groups.py`).
"""

import torch

from dapevo import lietorch_backends


class GroupOp(torch.autograd.Function):
    """Base class: dispatches to a backend op pair, passing `group_id` through."""

    @classmethod
    def forward(cls, ctx, group_id, *inputs):
        ctx.group_id = group_id
        ctx.save_for_backward(*inputs)
        out = cls.forward_op(ctx.group_id, *inputs)
        return out

    @classmethod
    def backward(cls, ctx, grad):
        error_str = "Backward operation not implemented for {}".format(cls)
        assert cls.backward_op is not None, error_str

        inputs = ctx.saved_tensors
        grad = grad.contiguous()
        grad_inputs = cls.backward_op(ctx.group_id, grad, *inputs)
        return (None,) + tuple(grad_inputs)


class Exp(GroupOp):
    """exponential map"""

    forward_op, backward_op = lietorch_backends.expm, lietorch_backends.expm_backward


class Log(GroupOp):
    """logarithm map"""

    forward_op, backward_op = lietorch_backends.logm, lietorch_backends.logm_backward


class Inv(GroupOp):
    """group inverse"""

    forward_op, backward_op = lietorch_backends.inv, lietorch_backends.inv_backward


class Mul(GroupOp):
    """group multiplication"""

    forward_op, backward_op = lietorch_backends.mul, lietorch_backends.mul_backward


class AdjT(GroupOp):
    """transposed adjoint operator"""

    forward_op, backward_op = lietorch_backends.adjT, lietorch_backends.adjT_backward


class Act3(GroupOp):
    """action on point"""

    forward_op, backward_op = lietorch_backends.act, lietorch_backends.act_backward


class Act4(GroupOp):
    """action on homogeneous point"""

    forward_op, backward_op = lietorch_backends.act4, lietorch_backends.act4_backward
