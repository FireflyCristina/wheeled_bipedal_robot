"""PPO actor and critic shared by the heading teacher and student."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from wheel_leg import ACTION, OBS, SCALE


class Policy(nn.Module):
    def __init__(self,width=64,history=1,hz=50):
        super().__init__()
        self.history,self.hz = history,hz
        self.width = width
        self.actor = nn.Sequential(nn.Linear(len(OBS)*history,width),nn.Tanh(),
                                   nn.Linear(width,width),nn.Tanh(),nn.Linear(width,len(ACTION)))
        self.critic = nn.Sequential(nn.Linear(len(OBS)*history,width),nn.Tanh(),
                                    nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        self.log_std = nn.Parameter(torch.full((len(ACTION),),-.95))

    @classmethod
    def from_checkpoint(cls, checkpoint, width=None, history=None, hz=None):
        if checkpoint["obs"]!=OBS or checkpoint["action"]!=ACTION or not np.array_equal(
                np.asarray(checkpoint["scale"],dtype=np.float32),SCALE):
            raise ValueError("incompatible policy interface")
        state = checkpoint["state_dict"]
        old = state["actor.0.weight"].shape[0]
        width = old if width is None else width
        if width<old:
            raise ValueError("cannot narrow an existing policy")
        frames = checkpoint.get("history",1)
        history = frames if history is None else history
        hz = checkpoint.get("hz",50) if hz is None else hz
        if history<frames:
            raise ValueError("cannot discard history")
        model = cls(old,frames,hz)
        model.load_state_dict(state)
        model.reward_version = checkpoint.get("config",{}).get("reward","v1")
        model.parking_gain = checkpoint.get("parking_gain")
        model.park_odom = checkpoint.get("park_odom",False)
        if width==old and frames==history:
            return model
        # Keep the rollout RNG identical to the narrow baseline. Extra units
        # start with random inputs but initially contribute zero to old outputs.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            wide = cls(width,history,hz)
            wide.reward_version = model.reward_version
            wide.parking_gain = model.parking_gain
            wide.park_odom = model.park_odom
            wide.log_std.copy_(model.log_std)
            for src,dst in ((model.actor,wide.actor),(model.critic,wide.critic)):
                for i in (0,2,4):
                    rows,cols = src[i].weight.shape
                    dst[i].weight[:rows,:cols].copy_(src[i].weight)
                    dst[i].weight[:rows,cols:].zero_()
                    dst[i].bias[:rows].copy_(src[i].bias)
            x = torch.randn(256,len(OBS)*history)
            original = x[:,:len(OBS)*frames]
            torch.testing.assert_close(wide(x),model(original),atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(wide.value(x),model.value(original),atol=1e-6,rtol=1e-5)
        return wide

    def distribution(self, observation):
        return Normal(self.actor(observation), self.log_std.clamp(-3,0).exp())

    def value(self, observation):
        return self.critic(observation).squeeze(-1)

    def forward(self, observation):
        return self.actor(observation).tanh()
