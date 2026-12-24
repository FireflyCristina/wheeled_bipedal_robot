"""Opt-in PPO interface for three-scale motion scoring."""
from env_060 import IdealTrial
import multi_reward as multi


class MultiTrial(IdealTrial):
    initial_memory = multi.Memory
    predict = staticmethod(multi.predict)
    weights = multi.DEFAULT

    def reward(self,target,actual,memory,*,failed=False):
        return multi.reward(target,actual,memory,failed=failed,weights=self.weights)
