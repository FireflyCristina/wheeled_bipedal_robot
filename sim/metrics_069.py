"""Event diagnostics only. Missing crossings stay null in the validation log."""
import numpy as np


def events(trace):
    rows = [q['ideal'] for q in trace]
    raw = np.array([i['raw'][:2] for i in trace])
    changes = np.flatnonzero(np.any(np.diff(raw,axis=0),axis=1))+1
    response,stops = [],[]
    for i,j in zip(changes,[*changes[1:],len(rows)]):
        for k,key in enumerate(('v','w')):
            goal = float(raw[i,k])
            if goal==raw[i-1,k]:
                continue
            series = np.array([r[key] for r in rows[i:j]])
            initial = float(rows[i][key+'0'])
            delta = goal-initial
            def crossing(level):
                if abs(delta)<(.03 if k==0 else .1):
                    return None
                ix = np.flatnonzero((series-initial)/delta>=level)
                return 5*(1+int(ix[0])) if ix.size else None
            response.append(dict(t_ms=5*int(i),axis=key,initial=initial,goal=goal,
                        t50_ms=crossing(.5),t90_ms=crossing(.9),
                        at_100_200_500_ms=[float(series[n-1]) if len(series)>=n else None
                                          for n in (20,40,100)]))
    i = 0
    while i<len(rows):
        tag = rows[i]['phase']
        if tag not in ('brake','recover'):
            i += 1
            continue
        j = i+1
        while j<len(rows) and rows[j]['phase']==tag:
            j += 1
        group = rows[i:j]
        v0 = float(group[0]['v0'])
        held = j<len(rows) and rows[j]['phase']=='hold'
        end = j
        while end<len(rows) and rows[end]['phase']=='hold':
            end += 1
        distances = [np.hypot(r['x']-group[0]['x0'],r['y']-group[0]['y0']) for r in rows[i:end]]
        stops.append(dict(t_ms=i*5,kind=tag,v0=v0,w0=float(group[0]['w0']),
            settled_ms=(j-i)*5 if held else None,
            max_distance_m=float(max(distances)),
            anchor_distance_m=float(distances[j-i-1]) if held else None,
            path_m=float(group[-1]['brake_m']),turn_rad=float(group[-1]['brake_rad']),
            rebound_m=float(.005*sum(max(0.,-r['v']*np.sign(v0)) for r in group)),
            peak_pitch_deg=float(np.degrees(max(abs(r['pitch_from_trim']) for r in group)))))
        i = j
    yaw = [r['anchor_yaw_error'] for r in rows if r['yaw_anchor']]
    def rms(a):
        return np.sqrt(np.mean(np.square(a),axis=0))
    return dict(response=response,stops=stops,
                yaw_hold_rms_rad=float(rms(yaw)) if yaw else None,
                estimator_rms_deg=np.degrees(rms([i['estimate_error'] for i in trace])).tolist(),
                oscillation_mean=float(np.mean([r['oscillation'] for r in rows])),
                x_target_rms_mm=(1000*rms([i['x_target'] for i in trace])).tolist(),
                x_actual_rms_mm=(1000*rms([i['legs'][:,0] for i in trace])).tolist())
