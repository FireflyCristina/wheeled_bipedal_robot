"""Batch adapter and paired evaluation for PPO on the detailed model."""
import numpy as np
import torch

from mujoco_env import WheelLeg3D


class DetailedBatch:
    def __init__(self, size, seed, robust=False):
        self.rng = np.random.default_rng(seed)
        self.envs = [WheelLeg3D(task="stand" if i%3==0 else "mixed",robust=robust,
                                slope_deg=(0,2,-2,-3,0,3)[i%6] if robust else 0)
                     for i in range(size)]
        self.observation = np.stack([self._reset(env) for env in self.envs])

    def _reset(self, env):
        obs,_ = env.reset(seed=int(self.rng.integers(0,2**31)))
        # Small randomized release perturbation, expressed in the free joint.
        env.data.qvel[0] = self.rng.uniform(-.06,.06)
        env.data.qvel[4] = self.rng.uniform(-.30,.30)
        return obs

    def observe(self):
        return self.observation.copy()

    def step(self, action):
        observations, rewards, dones = [], [], []
        for env, output in zip(self.envs,action):
            obs, reward, failed, timeout, _ = env.step(output)
            done = failed or timeout
            observations.append(self._reset(env) if done else obs)
            rewards.append(reward/3.9)
            dones.append(done)
        self.observation = np.stack(observations)
        return self.observe(),np.array(rewards,dtype=np.float32),np.array(dones),{}


def cases(seed, task, n):
    rng = np.random.default_rng(seed)
    for index in range(n):
        if task=="stand":
            command = [0.,0.,.100,0.]
        else:
            vx = rng.uniform(.08,.20)*(-1 if index%2 else 1)
            command = [vx,rng.uniform(-.7,.7),rng.uniform(.093,.115),rng.uniform(-.075,.075)]
        yield command, rng.uniform(-.08,.08), rng.uniform(-.40,.40)


@torch.no_grad()
def detailed_evaluate(policy, seed, task, n=4, horizon=250, robust=False):
    env = None
    results = []
    for command, velocity, rate in cases(seed,task,n):
        index = len(results)
        slope = (0.,-2.,2.,0.,-3.,3.)[index%6] if robust else 0.
        if env is None or robust:
            env = WheelLeg3D(task=task,robust=robust,slope_deg=slope)
        obs,_ = env.reset(seed=seed+index,options={"command":command})
        env.data.qvel[0],env.data.qvel[4] = velocity,rate
        scores, speed, yaw, height, roll, peak_pitch = [],[],[],[],[],0.
        for _ in range(horizon):
            action = policy(torch.from_numpy(obs)).numpy()
            obs,reward,failed,_,info = env.step(action)
            scores.append(reward)
            speed.append(info["body_speed_m_s"]-command[0])
            yaw.append(-env.data.sensor("body_gyro").data[2]-command[1])
            height.append(info["height_m"]-command[2])
            roll.append(info["roll_deg"]-np.rad2deg(command[3]))
            peak_pitch = max(peak_pitch,abs(info["pitch_deg"]))
            if failed:
                break
        rms = lambda values: float(np.sqrt(np.mean(np.square(values))))
        results.append(dict(completed=not failed, seconds=float(env.data.time),
                            score=float(sum(scores)/horizon), speed_rmse_m_s=rms(speed),
                            yaw_rmse_rad_s=rms(yaw), height_rmse_mm=1000*rms(height),
                            roll_rmse_deg=rms(roll), peak_pitch_deg=peak_pitch,
                            displacement_m=float(np.linalg.norm(env.data.qpos[:2]))))
    averages = {name:float(np.mean([r[name] for r in results])) for name in results[0]
                if name!="completed"}
    return dict(episodes=n,completed=sum(r["completed"] for r in results),**averages)
