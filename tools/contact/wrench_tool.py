"""Offline contact observation tool. No robot or motion-control interface.
Input: actual TCP kinematics, time-synchronized compensated external sensor wrench,
and an optional motion-segment log. See README.md for frames and gates.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R, Slerp

U = ['x_mm', 'y_mm', 'z_mm', 'rx_mrad', 'ry_mrad', 'rz_mrad']
W = ['Fx_N', 'Fy_N', 'Fz_N', 'Mx_Nmm', 'My_Nmm', 'Mz_Nmm']


def read_table(path, fields):
    with open(path, encoding="utf-8-sig") as f:
        a = np.array([[float(row[k]) for k in fields] for row in csv.DictReader(f)])
    if len(a) < 2 or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(f"Non-monotone time, invalid or missing samples in {path}")
    return a


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), 8) or 0.0
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump(path, obj):
    Path(path).write_text(json.dumps(clean(obj), allow_nan=False,
                          ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def sync(folder, c):
    # H is fixed during the episode. S = sensor, C = reported TCP, P = peg tip.
    a = read_table(folder/'tcp.csv', 't_s px_mm py_mm pz_mm qx qy qz qw'.split())
    b = read_table(folder/'ft.csv', 't_s fx_N fy_N fz_N mx_Nm my_Nm mz_Nm'.split())
    if np.max(abs(np.linalg.norm(a[:, 4:], axis=1) - 1)) > 0.01:
        raise ValueError('Check quaternion convention and normalization')
    for name, stream in [('tcp',a),('ft',b)]:
        if np.diff(stream[:,0]).max() > c['max_gap_s'][name] + 1e-9:
            raise ValueError(f'Clock gap in {name}. Split episode before analysis.')
    b[:, 0] += c['ft_time_correction_s']
    b = b[(b[:, 0] >= a[0,0]) & (b[:,0] <= a[-1,0])]
    if len(b) < 2:
        raise ValueError("No usable shared time interval")
    t = b[:, 0]
    p_bc = np.column_stack([np.interp(t, a[:,0], col) for col in a[:,1:4].T])
    r_bc = Slerp(a[:,0], R.from_quat(a[:,4:]))(t)
    r_hb = R.from_quat(c['q_BH_xyzw']).inv()
    r_hc = r_hb * r_bc
    r_hs = r_hc * R.from_quat(c['q_CS_xyzw'])
    r_hp = r_hc * R.from_quat(c['q_CP_xyzw'])
    p_cp = np.array(c['p_CP_mm'])
    p_hp = r_hb.apply(p_bc - c['p_BH_mm']) + r_hc.apply(p_cp)
    r_sp = r_hc.apply(p_cp - c['p_CS_mm'])
    f = r_hs.apply(b[:,1:4])
    m = r_hs.apply(b[:,4:7]*1000.) - np.cross(r_sp, f)
    return t, p_hp, r_hp, np.c_[f,m]


def diff_pose(a,b):
    return np.r_[b['p']-a['p'], (b['r']*a['r'].inv()).as_rotvec()*1000]


def plateau(data, end, c):
    t,p,r,w = data
    ii = (t > end-c['window_s']+1e-10) & (t <= end+1e-10)
    if ii.sum() < c['min_samples'] or t[ii][-1] < end-c['max_gap_s']['ft']-1e-9 or \
            t[ii][0] > end-c['window_s']+c['max_gap_s']['ft']+1e-9:
        raise ValueError(f'Incomplete stable window ending at {end}')
    pm = np.median(p[ii],axis=0)
    rm = r[ii].mean()
    wm = np.median(w[ii],axis=0)
    d = np.c_[p[ii]-pm,(r[ii]*rm.inv()).as_rotvec()*1000,w[ii]-wm]
    spread = np.quantile(abs(d),.95,axis=0)
    return dict(p=pm,r=rm,w=wm,spread=spread,
                stable=bool(np.all(spread <= np.array(c['stable_abs95']))))


def detect(data,c):
    # Fallback event candidates for logs without a command file.
    # Windows must settle in both pose and wrench. No automatic contact labels.
    t = data[0]
    width = c['window_s']
    steady = []
    step = width/2
    for end in np.arange(t[0]+width, t[-1]+1e-10, step):
        v = plateau(data,end,c)
        if not v['stable']:
            continue
        if steady and end-steady[-1][2] < 1.1*step and \
                np.all(abs(diff_pose(steady[-1][1],v)) <= np.array(c['stable_abs95'][:6])) and \
                np.all(abs(v['w']-steady[-1][1]['w']) <= np.array(c['stable_abs95'][6:])):
            old_t,old_v,_=steady[-1]
            # Select the quietest of overlapping candidates.
            scores=[max(item['spread']/np.array(c['stable_abs95'])) for item in (old_v,v)]
            steady[-1] = (end,v,end) if scores[1]<=scores[0] else (old_t,old_v,end)
        else:
            steady.append((end,v,end))
    events = []
    for i,((a,_,_),(b,_,_)) in enumerate(zip(steady,steady[1:])):
        if b-a+1e-10 >= width:
            events.append(dict(id=f'auto{i}',start_s=a,end_s=b))
    return events


def segment(data,ev,c):
    t,_,_,w = data
    start,end = float(ev['start_s']),float(ev['end_s'])
    if end-start+1e-9 < c['window_s']:
        raise ValueError('Start/end windows overlap')
    a,b = plateau(data,start,c),plateau(data,end,c)
    u = diff_pose(a,b)
    dw = b['w']-a['w']
    ii = (t>=start-1e-10)&(t<=end+1e-10)
    def mag(x):
        return np.linalg.norm(x,axis=-1)
    def norms(y):
        return np.array([mag(y[:2]),mag(y[3:5])])
    cmd = ev.get('cmd_z_mm')
    ratio = None if cmd is None or abs(cmd)<1e-9 else u[2]/cmd
    return dict(id=ev['id'], t_s=[start,end], actual_du=u, dw_tip=dw,
                w_initial=a['w'],w_end=b['w'],cmd_z_mm=cmd,progress_ratio=ratio,
                delta_norm_Fxy_N_Mxy_Nmm=norms(b['w'])-norms(a['w']),
                peak_Fxy_N=mag(w[ii,:2]).max(),peak_Mxy_Nmm=mag(w[ii,3:5]).max(),
                peak_abs_Fz_N=abs(w[ii,2]).max(),
                stable=a['stable'] and b['stable'],
                endpoint_abs95_max=np.maximum(a['spread'],b['spread'])),a,b


def fit_response(x,y,c):
    """Fit dw = J du for a declared subset. Other axes must have stayed quiet."""
    inputs,outputs=c['inputs'],c['outputs']
    select=[U.index(k) for k in inputs]
    target=[W.index(k) for k in outputs]
    ignored=[i for i in range(6) if i not in select]
    if len(set(select))!=len(select) or not select:
        raise ValueError('inputs must be distinct and nonempty')
    n,p=len(x),len(select)
    ans=dict(status='unavailable',n_outbound=n,inputs=inputs,outputs=outputs,
             unestimated_inputs=[U[i] for i in ignored],J=None)
    if not n:
        return dict(ans,reason='no_validated_probe_pairs')
    x,y=np.asarray(x),np.asarray(y)
    scale=np.array(c['motion_scale'])[select]
    if np.any(scale<=0):
        raise ValueError('motion_scale must be positive')
    if ignored and np.any(np.abs(x[:,ignored])>np.array(c['unmodeled_max'])[ignored]):
        return dict(ans,reason='motion_on_an_unmodeled_axis')
    a=x[:,select]/scale
    s=np.linalg.svd(a,compute_uv=False)
    rank=int(np.sum(s>max(c['min_scaled_singular'],s[0]/c['max_condition'])))
    ans.update(rank=rank,scaled_singular_values=s,input_scale=scale,
               observed_min=x[:,select].min(0),observed_max=x[:,select].max(0))
    if rank<p:
        return dict(ans,reason='insufficient_independent_motion')
    ans['condition_scaled']=s[0]/s[-1]
    if n<2*p or (a.min(0)>-c['min_fraction']).any() or (a.max(0)<c['min_fraction']).any():
        return dict(ans,reason='insufficient_bidirectional_coverage')
    yy=y[:,target]
    b=np.linalg.lstsq(a,yy,rcond=None)[0]
    residual=yy-a@b
    rmse=np.sqrt((residual**2).mean(0))
    ans.update(rmse=rmse,peak_abs_response=np.max(abs(yy),axis=0))
    if np.any(rmse>np.array(c['rmse_max'])[target]):
        return dict(ans,reason='large_model_residual')
    if np.any(np.max(abs(yy),axis=0)<np.array(c['min_output_change'])[target]):
        return dict(ans,reason='response_below_resolution')
    ans.update(status='local_estimate',J=b.T/scale,
               validity='same contact regime, load and reference point, local interpolation only')
    return ans


def auto_pair(events, records, c):
    """Seek consecutive out-and-back excursions ending at the current reference.
    Recognizes geometry only, never asserts that contact topology is known.
    """
    selected=[U.index(k) for k in c['inputs']]
    quiet=[k for k in range(6) if k not in selected]
    ref=records[-1][2]
    def near(v):
        return (np.all(abs(diff_pose(ref,v))<=np.array(c['return_du_max'])) and
                np.all(abs(v['w']-ref['w'])<=np.array(c['return_dw_max'])))
    for i in range(len(events)-2,-1,-2):
        l,a,b=records[i]
        back,bs,be=records[i+1]
        if not all([near(a),near(be),l['stable'],back['stable']]):
            break
        if abs(events[i]['end_s']-events[i+1]['start_s'])>1e-6:
            break
        if np.any(abs(l['actual_du'][quiet])>np.array(c['unmodeled_max'])[quiet]):
            break
        if np.max(abs(l['actual_du'][selected])/np.array(c['motion_scale'])[selected])<c['min_fraction']:
            break
        events[i]['fit']=True
        events[i+1]['return_of']=events[i]['id']


def evaluate_candidate(packet, proposal):
    """Optional numeric service. Only the caller chooses a candidate endpoint."""
    m=packet['local_response']
    if m.get('J') is None:
        return dict(status='unavailable',reason=m.get('reason'))
    if set(proposal)!=set(m['inputs']):
        return dict(status='unavailable',reason='specify_all_and_only_identified_axes')
    v=np.array([proposal[k] for k in m['inputs']],float)
    if not np.isfinite(v).all():
        raise ValueError('Nonfinite candidate')
    # Intersect the observed motion hull, never just test per-axis ranges.
    hull=np.array([row['du'] for row in packet['probes_in_model_order']]+[[0.]*len(v)])
    scale=np.array(m['input_scale'])
    weights=linprog(np.zeros(len(hull)),A_eq=np.vstack([(hull/scale).T,np.ones(len(hull))]),
                    b_eq=np.r_[v/scale,1.],bounds=(0,None),method="highs")
    if not weights.success:
        return dict(status='unavailable',reason='outside_observed_motion_hull')
    initial=np.array([packet['now']['w_tip'][k] for k in m['outputs']])
    dy=np.array(m['J'])@v
    return clean(dict(status='conditional_prediction_only',model_status=m['status'],
                      delta=dict(zip(m['outputs'],dy)),endpoint=dict(zip(m['outputs'],initial+dy)),
                      warning='No prediction of transient peaks, insertion success or contact changes.'))


def analyze(folder, cfg_name='config.json', auto=False):
    folder=Path(folder)
    c=json.loads((folder/cfg_name).read_text(encoding='utf8'))
    data=sync(folder,c)
    events=detect(data,c) if auto else c['segments']
    if not events:
        raise ValueError("No paired stable windows. Check timing and thresholds.")
    for i,ev in enumerate(events):
        if i and ev['start_s']<events[i-1]['end_s']-1e-9:
            raise ValueError('Unordered or overlapping segments')
    records=[segment(data,e,c) for e in events]
    if auto:
        auto_pair(events,records,c)
    ledger=[s[0] for s in records]
    x,y,accepted,problems=[],[],[],[]
    anchor=None
    def check(a,b,which):
        if np.any(abs(diff_pose(a,b))>np.array(c['return_du_max'])) or \
              np.any(abs(a['w']-b['w'])>np.array(c['return_dw_max'])):
            problems.append(which)
    for i,e in enumerate(events):
        # Only declared outward excursions in one verified contact episode.
        if not e.get('fit',False):
            continue
        l,a,b=records[i]
        if anchor is None:
            anchor=a
        check(anchor,a,e['id']+':baseline_changed')
        if not l['stable'] or (not auto and not e.get('same_contact',False)):
            problems.append(e['id']+':unverified_or_transient')
        if i+1>=len(events) or events[i+1].get('return_of')!=e['id']:
            problems.append(e['id']+':missing_return')
            continue
        back,bs,be=records[i+1]
        if not back['stable']:
            problems.append(e['id']+':unstable_return')
        check(b,bs,e['id']+':changed_before_return')
        check(a,be,e['id']+':return_drift')
        l['return_du']=diff_pose(a,be)
        l['return_dw']=be['w']-a['w']
        x.append(l['actual_du'])
        y.append(l['dw_tip'])
        accepted.append(l['id'])
    now=records[-1][2]
    if anchor is not None:
        check(anchor,now,'not_back_at_identification_anchor')
        if not now['stable']:
            problems.append('unstable_current_pose')
    model=fit_response(x,y,c)
    if auto and model.get('J') is not None:
        model.update(status='provisional_contact_unverified')
    if problems:
        model.update(status='unavailable',J=None,reason='invalid_segment_or_reference',issues=problems)
    in_ids=[U.index(k) for k in c['inputs']]
    out_ids=[W.index(k) for k in c['outputs']]
    brief=[dict(id=l['id'],du=l['actual_du'][in_ids],dw=l['dw_tip'][out_ids])
           for l in ledger if l['id'] in accepted]
    pushes=[dict(id=l['id'],actual_z_mm=l['actual_du'][2],cmd_z_mm=l['cmd_z_mm'],
                 progress_ratio=l['progress_ratio'],Fz_N=[l['w_initial'][2],l['w_end'][2]])
            for l in ledger if l['cmd_z_mm'] is not None and l['cmd_z_mm']>0]
    # Always include the last motion. Fit-only columns have names and units in model.
    latest=ledger[-1]
    recent=[dict(id=l['id'],du=l['actual_du'],dw=l['dw_tip'],stable=l['stable'],
                 peak_abs_Fz_N=l['peak_abs_Fz_N']) for l in ledger[-3:]]
    packet=dict(source=c['source'],frame='H fixed, +z insertion, right hand, environment on peg',
                reference='moving peg tip P',time_s=latest['t_s'][1],
                now=dict(w_tip=dict(zip(W,now['w'])),stable=now['stable'],
                         Fxy_N=np.linalg.norm(now['w'][:2]),Mxy_Nmm=np.linalg.norm(now['w'][3:5])),
                last_commanded_advance=pushes[-1] if pushes else None,
                recent=dict(du_order=U,dw_order=W,segments=recent),
                probes_in_model_order=brief,local_response=model)
    return clean(packet),clean(dict(du_order=U,dw_order=W,segments=ledger))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--auto',action='store_true',help='infer plateau pairs, mark estimates provisional')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    packet,log=analyze(args.folder,auto=args.auto)
    args.out.mkdir(exist_ok=True,parents=True)
    dump(args.out/'agent.json',packet)
    dump(args.out/'ledger.json',log)
    print(json.dumps(packet['local_response'],ensure_ascii=False,indent=2))
