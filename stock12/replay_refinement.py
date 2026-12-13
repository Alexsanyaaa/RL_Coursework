"""Bounded matched refinement with fresh-replay warmup and full ensemble evaluation."""
from stable_baselines3 import PPO,SAC,TD3
CLASSES = {'ppo': PPO, 'sac': SAC, 'td3': TD3}


def fresh_replay_warmup(model, transitions=256):
    """learning_starts is absolute in SB3, including after load/reset=False."""
    if isinstance(model, PPO):
        return None
    if model.replay_buffer.size() != 0:
        raise ValueError('Warmup adjustment applies only to a new empty replay')
    if transitions < model.batch_size:
        raise ValueError('Collect at least one full batch before updates')
    model.learning_starts = int(model.num_timesteps)+transitions
    return model.learning_starts


def load_model(algorithm, path, **kwargs):
    return CLASSES[algorithm].load(path, device='cpu',
        **({} if algorithm == 'ppo' else {'buffer_size': 20000 if 'env' in kwargs else 1}), **kwargs)
