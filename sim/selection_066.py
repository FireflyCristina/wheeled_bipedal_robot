"""066 uses validation return alone. All physical diagnostics are descriptive."""
import numpy as np


def pitch_bands(trace):
    # Contiguous steady windows only. Do not join two sides of an impulse.
    groups=[]
    current=[]
    for row in trace:
        if not row['steady'] or row['push']:
            current=[]
            continue
        if not current or current[-1]['segment']!=row['segment']:
            current=[]
            groups.append(current)
        current.append(row)
    x=np.arange(200)-99.5
    window=np.hanning(200)
    peaks=[]
    for group in groups:
        pitch=np.degrees([r['pitch'] for r in group])
        for end in range(len(group),199,-100):
            p=pitch[end-200:end]
            residual=p-p.mean()-x*(p@x)/(x@x)
            power=2*abs(np.fft.rfft(window*residual))**2/(200*(window@window))
            peaks.append([np.sqrt(power[i:j].sum()) for i,j in ((1,5),(5,15),(15,41))])
    return np.max(peaks,axis=0).tolist() if peaks else None


def describe(trace,planned):
    errors=np.array([i['error'] for i in trace])
    refs=np.array([i['ref'] for i in trace])
    parked=[i['drift'] for i in trace if i.get('drift_valid',
            not any(i['raw'][:2]) and not any(i['ref'][:2]))]
    result=dict(validation_return=float(sum(i['motion_reward'] for i in trace)/planned),
                pitch_detrended_deg=pitch_bands(trace),
                mae=np.mean(abs(errors),axis=0).tolist(),
                park_rms_m=float(np.sqrt(np.mean(np.square(parked)))) if parked else None)
    for j,key in enumerate(('v','w')):
        active=refs[:,j]!=0
        signed=errors[active,j]*np.sign(refs[active,j])
        result[key+'_overspeed']=float(np.maximum(signed,0).mean()) if signed.size else None
        result[key+'_underspeed']=float(np.maximum(-signed,0).mean()) if signed.size else None
    if 'drift_valid' in trace[0]:
        from metrics_069 import events
        result.update(events(trace))
    return result


def assess(rows):
    by_case={}
    for r in rows:
        by_case.setdefault(r['case'],[]).append(r['validation_return'])
    value=float(np.mean([np.mean(values) for values in by_case.values()]))
    if not np.isfinite(value):
        raise ValueError('nonfinite validation return')
    return dict(selection='return_only',validation_return=value,score=-value,
                falls=sum(int(r['fall']) for r in rows),qualified=None)
