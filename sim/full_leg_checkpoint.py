"""Commit checkpoints beside their destination so replacement stays atomic."""
import torch


def save(path, state):
    temp = path.with_suffix(path.suffix+'.tmp')
    torch.save(state,temp)
    temp.replace(path)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)
