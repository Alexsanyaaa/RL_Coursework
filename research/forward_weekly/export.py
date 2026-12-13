"""Export the weekly ensembles and the yearly forecast model for torch/catboost-free inference.

python -m research.forward_weekly.export --out runs/forward_weekly_package_20261105
"""
import numpy as np


def actor_arrays(model,algo):
    import torch
    if algo=='sac':layers=[m for m in model.actor.latent_pi if isinstance(m,torch.nn.Linear)]+[model.actor.mu]
    elif algo=='td3':layers=[m for m in model.actor.mu if isinstance(m,torch.nn.Linear)]
    else:layers=[m for m in model.policy.mlp_extractor.policy_net if isinstance(m,torch.nn.Linear)]+[model.policy.action_net]
    if len(layers)!=3:raise ValueError('Unexpected actor depth')
    return {**{f'w{k}':l.weight.detach().numpy().astype(np.float64) for k,l in enumerate(layers)},**{f'b{k}':l.bias.detach().numpy().astype(np.float64) for k,l in enumerate(layers)}}
