"""One hook interface for block outputs and MLP neurons."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch


def blocks(model):
    for parent, attr in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers")):
        layers = getattr(getattr(model, parent, None), attr, None)
        if layers is not None and len(layers):
            return layers
    raise ValueError("Expected decoder blocks at model.layers, transformer.h or gpt_neox.layers")


def modules(model, site):
    layers = blocks(model)
    if site == "residual":
        return list(layers)
    if site != "mlp":
        raise ValueError("site must be 'residual' or 'mlp'")
    projections = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        for attr in ("down_proj", "c_proj", "dense_4h_to_h"):
            if hasattr(mlp, attr):
                projections.append(getattr(mlp, attr))
                break
        else:
            raise ValueError("site='mlp' requires an accessible dense MLP output projection")
    return projections


@contextmanager
def hooks(model, site, callback, layers=None):
    """A callback returns a replacement tensor or None to leave the site unchanged."""
    targets = modules(model, site)

    def apply(index, payload):
        x = payload[0] if isinstance(payload, tuple) else payload
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise ValueError("Expected [batch, tokens, width] activations")
        y = callback(index, x)
        if y is None:
            return None
        return (y, *payload[1:]) if isinstance(payload, tuple) else y

    def before(index, _module, args):
        return apply(index, args)

    def after(index, _module, _args, output):
        return apply(index, output)

    with ExitStack() as stack:
        for layer in range(len(targets)) if layers is None else layers:
            if not 0 <= layer < len(targets):
                raise ValueError(f"Requested invalid layer {layer}")
            module = targets[layer]
            if site == "mlp":
                handle = module.register_forward_pre_hook(partial(before, layer))
            else:
                handle = module.register_forward_hook(partial(after, layer))
            stack.callback(handle.remove)
        yield len(targets)
