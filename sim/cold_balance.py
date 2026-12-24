"""Random actor and critic, learning from differentiable short physical rollouts."""
from pathlib import Path
import argparse
import math
import torch
from train_ppo import Policy,OBS,ACTION,SCALE


def train(root,seed,steps, factory=Policy, boost=True, resume=False, parking_input=False):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = factory(128,8,200)
    agile = getattr(net,'agile_cold',False)
    observed = getattr(net,'cold_observer',False)
    free_pitch = getattr(net,'free_pitch',False)
    if observed:
        from observer_068 import SAG, HALF_TRACK, LEG_TAU
    opt = torch.optim.Adam(net.actor.parameters(),lr=.0015)
    start = 0
    if factory is not Policy:
        from full_leg_checkpoint import load,save
        path = root/'cold_latest.pt'
        if resume:
            state = load(path)
            start = state['steps']
            if (state['seed']!=seed or start>steps or state['boost']!=boost
                    or state.get('parking_input',False)!=parking_input):
                raise ValueError('incompatible cold checkpoint or step budget')
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
        def commit(done):
            save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),steps=done,
                           seed=seed,boost=boost,parking_input=parking_input,rng=torch.get_rng_state()))
        if not resume:
            commit(0)
    n = 384
    def rand(scale):
        return (torch.rand(n)*2-1)*scale
    for k in range(start,steps):
        if factory is not Policy and (root/'STOP').exists():
            commit(k)
            raise KeyboardInterrupt
        if k in (200,400):
            opt.param_groups[0]['lr'] *= .45
        pitch = rand(.08)
        rate = rand(.55)
        speed = rand(.22)
        yaw = rand(.6)
        drive = rand(.35)
        turn = rand(1.2)
        turn[:n//3] = 0
        drive[n//4:n//2] = 0
        lean = rand(.21)
        room = .0825*lean.sin().abs()
        height = (.105+rand(.03)).clamp(.085+room,.135-room)
        bias = rand(.025)
        force = rand(.25)
        moment = rand(.2)
        zero = torch.zeros(n)
        if parking_input:
            parked = (drive==0) & (turn==0)
            # Simulate displaced starts in the stationary subset. Wheel travel
            # is the policy estimate, horizontal motion supplies the objective.
            displacement = rand(.05)*parked
            travel = displacement
        old = torch.stack([zero,zero,zero-.4,zero],1)
        if observed:
            estimated_h,estimated_off = zero+.1,zero
        scale = torch.tensor(SCALE)
        gain = 1+rand(.18)
        cost = 0
        frames = []
        horizon = 18 if k<40 else 32 if k<140 else 48
        for t in range(horizon):
            wheel = (speed+.13*rate)/.0315
            parking = travel if parking_input else zero
            obs = torch.stack([pitch+bias,rate,zero,zero,yaw,wheel-2.62*yaw,wheel+2.62*yaw,
                               zero,zero,parking,drive,turn,height-.1,lean,*old.unbind(1)],1)/scale
            if observed:
                # The reduced plant is planar. Pitch/rate are already
                # nose-up, relative to trim; yaw is right-positive.
                obs[:,7] = (estimated_h-SAG-.100)/scale[7]
                obs[:,8] = estimated_off/(HALF_TRACK*scale[8])
                obs = torch.cat((obs,torch.stack([zero]*6+[parked.float(),drive/scale[10],
                                turn/scale[11],zero],1)),1)
                if free_pitch:
                    obs = torch.cat((obs,torch.stack([zero,parked.float(),zero,zero],1)),1)
            frames.insert(0,obs)
            # 10 ms integration, approximately matching the history span.
            if observed:
                history = [frames[min((i+1)//2,t)].clone() for i in range(8)]
                for i,frame in enumerate(history):
                    frame[:,27] = (max(0,2*t-i)%4)/3
                x = torch.cat(history,1)
            else:
                x = torch.cat([frames[min(i//2,t)] for i in range(8)],1)
            action = net(x.clamp(-8,8))
            if observed:
                if t%2:
                    action = torch.cat((action[:,:2],old[:,2:]),1)
                else:
                    action = action[:,:4]
            common,diff,h,r = action.unbind(1)
            voltage = 6.5*common
            if boost:
                voltage = voltage+(.45*6.5*common).clamp(-.85,.85)
            split = diff*6.5
            # Smooth dead zone, back EMF, effective delay and pitch-drive coupling.
            l = voltage+split
            rt = voltage-split
            a = l-.58*(l*1.55).tanh()
            b = rt-.58*(rt*1.55).tanh()
            torque = gain*(.5*(a+b)-.086*wheel)
            twist = .5*(a-b)-.23*yaw
            if parking_input:
                travel = travel+.01*.0315*wheel*parked
                displacement = displacement+.01*speed*parked
                cost = cost+(displacement/.08).square()
            speed = speed+.01*(-7.8*pitch-.16*force)
            rate = rate+.01*(125*pitch+15.8*force)
            pitch = pitch+.01*rate
            yaw = yaw+.01*(5.5*moment-1.8*yaw)
            force = force+.58*(torque-force)
            moment = moment+.58*(twist-moment)
            mid = .11+.025*h
            off = .0825*(r*math.radians(12)).sin()
            if observed:
                # The assumed servo target becomes available after 20 ms.
                if t%2:
                    alpha = 1-(1-.005/LEG_TAU)**4
                    estimated_h = estimated_h+alpha*(mid-estimated_h)
                    estimated_off = estimated_off+alpha*(off-estimated_off)
            posture = ((pitch/.12).square()+.12*rate.square() if agile else
                       (pitch/.065).square()+.4*rate.square()+.06*action.square().mean(1)
                       +.10*(action-old).square().mean(1))
            if free_pitch or getattr(net,"relaxed_posture",False):
                posture = (.45*(pitch/.12).square()+.09*rate.square()
                           +((pitch.abs()-.24).relu()/.09).square())
            cost = cost+(posture+((speed-drive)/.23).square()
                         +((yaw-turn)/.65).square()
                         +.45*((mid-height)/.018).square()+.45*((off-.0825*lean.sin())/.014).square()
                         +.5*((room+(mid-.11).abs()-.025).relu()/.01).square())
            old = action
        loss = cost.mean()/horizon
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if factory is not Policy:
            if (k+1)%10==0 or k==steps-1:
                commit(k+1)
                print(f'S0 {k+1}/{steps} loss={loss.item():.5f}',flush=True)
            continue
        if k%50==0 or k==steps-1:
            print(k,float(loss),float(pitch.detach().abs().mean()),flush=True)
            torch.save(dict(state_dict=net.state_dict(),obs=OBS,action=ACTION,scale=SCALE.tolist(),
                 history=8,hz=200,park_odom=True,parking_gain=1.,width=128,update=k+1,
                 config=dict(reward='v3',seed=str(seed),origin='random')),root/'balance.pt')
    return net


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--seed',type=int,default=10181)
    parser.add_argument('--steps',type=int,default=500)
    args = parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=False)
    train(args.root,args.seed,args.steps)
