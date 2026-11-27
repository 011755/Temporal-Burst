"""Explicit model factories; legacy training scripts are never imported."""
import importlib.util
import random
import sys
from functools import partial

import numpy as np
import torch
from torch import nn
from torchvision import transforms

from .config import REPO_ROOT


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def reset_model(model):
    # Both clock_driven and activation_based nodes expose reset().
    for node in model.modules():
        if callable(getattr(node, "reset", None)):
            node.reset()


def _vendor_module(dataset, filename):
    name = "_temporal_burst_" + dataset + "_" + filename
    if name not in sys.modules:
        path = REPO_ROOT / "third_party" / "spikformer" / dataset / (filename + ".py")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load vendored module: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class SEWWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.transpose(0, 1).contiguous()).mean(dim=0)


def build_model(dataset, architecture, num_classes, seed=2026):
    seed_all(seed)
    if architecture == "Spikformer":
        cls = _vendor_module(dataset, "model").Spikformer
        model = cls(
            img_size_h=128, img_size_w=128, patch_size=16, in_channels=2,
            num_classes=num_classes, embed_dims=256, num_heads=16, mlp_ratios=4,
            depths=2, sr_ratios=1, qkv_bias=False,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_rate=0., drop_path_rate=0.1,
        )
        if model.head.out_features != num_classes:
            raise AssertionError("Spikformer output class mismatch")
        return model
    if architecture == "SEW-ResNet18":
        from spikingjelly.activation_based.model import sew_resnet
        from spikingjelly.activation_based import neuron, surrogate, layer, functional
        net = sew_resnet.sew_resnet18(
            spiking_neuron=neuron.LIFNode, surrogate_function=surrogate.ATan(),
            num_classes=num_classes, cnf="ADD", tau=2., decay_input=True,
            v_threshold=1., v_reset=0., detach_reset=False,
        )
        net.conv1 = layer.Conv2d(2, 64, kernel_size=3, stride=1, padding=1, bias=False)
        functional.set_step_mode(net, "m")
        functional.set_backend(net, "torch")
        if net.fc.out_features != num_classes:
            raise AssertionError("SEW output class mismatch")
        return SEWWrapper(net)
    raise ValueError("Architecture must be Spikformer or SEW-ResNet18")


def augmentation(dataset):
    return transforms.RandomHorizontalFlip(p=0.5), _vendor_module(dataset, "autoaugment").SNNAugmentWide()


def model_identity(model):
    neurons = []
    for path, node in model.named_modules():
        if hasattr(node, "v_threshold") and callable(getattr(node, "reset", None)):
            neurons.append({
                "path": path, "type": type(node).__module__ + "." + type(node).__name__,
                **{key: getattr(node, key, None) for key in
                   ("tau", "decay_input", "v_threshold", "v_reset", "detach_reset", "backend", "step_mode")},
                "surrogate": type(getattr(node, "surrogate_function", None)).__name__,
            })
    return {
        "class": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters()),
        "neurons": neurons, "input": "B,T,2,H,W",
        "readout": "mean_over_all_T; Spikformer also mean_over_spatial_tokens",
    }
