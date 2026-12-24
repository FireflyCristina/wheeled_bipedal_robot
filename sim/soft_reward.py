"""061: soft height metric on top of V6, independent of the responding policy."""
from dataclasses import dataclass
from math import exp
import ideal_reward as base


@dataclass(frozen=True)
class Memory:
    motion: base.Memory = base.Memory()
    nominal: float = .100
    offset: float = 0.
    activity: float = 0.
    quiet_ticks: int = 0

    @property
    def mask(self):
        # Coefficients multiply squared errors, not residuals.
        return (.25+.75*self.activity, .18+.82*self.activity, .08)

    def height_cost(self, dh, dv, height):
        relative,speed,absolute = self.mask
        return (relative*(dh/.005)**2 + speed*(dv/.018)**2
                + absolute*((height-self.nominal)/.010)**2)


def predict(s,command,mem=Memory(),*,gain=.30,planar=None):
    # Run the height ramp on a virtual axis, so sag cannot generate lift commands.
    ref = s._replace(h=mem.nominal,vz=mem.motion.lift_rate)
    target,motion = base.predict(ref,command,mem.motion,gain=gain,planar=planar)
    changed = abs(motion.height_cmd-mem.motion.height_cmd)>1e-9
    # A continuous stick sweep has one anchor, not a new anchor on each packet.
    offset = mem.offset
    if mem.motion.tick==0 or (changed and mem.activity<.05 and mem.quiet_ticks>=40):
        offset = s.h-mem.nominal
    demand = min(1.,max(abs(motion.height_cmd-mem.nominal)/.005,abs(target.vz)/.035))
    tau = .060 if demand>mem.activity else .40
    activity = demand+(mem.activity-demand)*exp(-base.DT/tau)
    quiet = 0 if changed else mem.quiet_ticks+1
    return target._replace(h=target.h+offset),Memory(motion,target.h,offset,activity,quiet)


def reward(target,actual,memory,*,failed=False):
    score,info = base.reward(target,actual,memory.motion,failed=failed,height_metric=memory.height_cost)
    e = info['residual']
    info.update(height_mask=memory.mask,nominal_h=memory.nominal,
                height_cost=memory.height_cost(e.h,e.vz,actual.h))
    return score,info
