"""On-device early probe for grasps in either of two finger slots."""

from pen_balance import early
from pen_delay import upper_slot


def command(net, q):
    """Choose the approach by the measured hand posture alone."""
    if upper_slot(net, q):
        return (net["up_probe"] - net["upper_offset"])[net["upper_permutation"]]
    return net["probe"]


def prior(net, px, q, memory):
    if memory is not None:
        return memory
    if upper_slot(net, q[0]):
        enc = q[:, net["upper_permutation"]] + net["upper_offset"]
        return early(
            {k[3:]: v for k, v in net.items() if k.startswith("up_both_")}, px, enc
        )
    return early(net, px, q)
