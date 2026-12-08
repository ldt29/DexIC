from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from .common import SIDES, contact_mask
from .geometry import object_frame


def temporal(q,hz):
    q=np.asarray(q,float)
    if q.ndim==1:q=q[:,None]
    v=np.diff(q,axis=0)*hz
    acc=np.diff(q,n=2,axis=0)*hz**2
    jerk=np.diff(q,n=3,axis=0)*hz**3
    reversals=[]
    for j in range(q.shape[1]):
        sign=np.sign(v[:,j][np.abs(v[:,j])>.05])
        reversals.append(int(np.count_nonzero(sign[1:]!=sign[:-1])))
    return {'frames':len(q),'joints':q.shape[1],
            'acc_rms_rad_s2':float(np.sqrt(np.mean(acc**2))) if acc.size else 0.,
            'jerk_rms_rad_s3':float(np.sqrt(np.mean(jerk**2))) if jerk.size else 0.,
            'reversal_count':sum(reversals),
            'reversals_per_joint_s':float(np.mean(reversals)/(len(q)/hz)),
            'adjacent_velocity_reversal_fraction':float(np.mean((v[1:]*v[:-1]<0)&(np.abs(v[1:])>.05)&(np.abs(v[:-1])>.05))) if len(v)>1 else 0.,
            'max_abs_velocity_rad_s':float(np.max(np.abs(v),initial=0))}


def limit_metrics(body,fingers,robot,hz):
    names=robot.body_names+sum([robot.finger_names[s] for s in SIDES],[])
    q=np.concatenate([body]+[fingers[s] for s in SIDES],axis=1)
    lo,hi,vel=np.array([robot.limits[n] for n in names]).T
    over=np.maximum(np.maximum(lo-q,q-hi),0.)
    vover=np.maximum(np.abs(np.diff(q,axis=0))*hz-vel,0.)
    groups={}
    for name,mask in [('body',np.arange(len(names))<31),('fingers',np.arange(len(names))>=31)]:
        groups[name]={'position_violation_count':int(np.sum(over[:,mask]>1e-6)),
                      'velocity_violation_count':int(np.sum(vover[:,mask]>1e-5)),
                      'max_position_overrun_rad':float(np.max(over[:,mask],initial=0)),
                      'max_velocity_overrun_rad_s':float(np.max(vover[:,mask],initial=0))}
    maximum=0.
    mapping={n:q[:,i] for i,n in enumerate(names)}
    for p,(a,alpha,beta) in robot.couplings.items():maximum=max(maximum,float(np.max(np.abs(mapping[p]-alpha*mapping[a]-beta))))
    groups['max_coupling_residual_rad']=maximum
    return groups


def measure_geometry(robot,obj,source,x,hz=50,optimized=False):
    p,_,_=robot.fk(x,source,hz,optimized)
    po,rot=object_frame(p,source,hz)
    surface=np.flatnonzero(robot.points.category==2)
    sd,_,uncertain,closest,directions=obj.exact(po[:,surface],closest=True)
    n=len(x)
    hand_min=np.full((n,2),np.nan);hand_abs=hand_min.copy();wrist_min=hand_min.copy()
    link_min=np.full((n,2,5,4),np.nan);link_abs=link_min.copy();palm_min=hand_min.copy()
    group_min=np.full((n,2,6),np.nan);group_abs=group_min.copy();group_direction=np.zeros((n,2,6,3))
    hand_near=np.zeros((n,2),bool);uncertain_count=np.zeros((n,2),int)
    opposed=np.zeros((n,2),bool);opposed_outside=np.zeros((n,2),bool);thumb_opposed=np.zeros((n,2),bool)
    ids_frame=np.arange(n)
    for side in range(2):
        mask=robot.points.side[surface]==side
        hand_min[:,side]=np.min(sd[:,mask],axis=1);hand_abs[:,side]=np.min(np.abs(sd[:,mask]),axis=1)
        uncertain_count[:,side]=uncertain[:,mask].sum(axis=1)
        for digit in range(6):
            digit_mask=mask&(robot.points.digit[surface]==(digit if digit<5 else -1))
            if not np.any(digit_mask):continue
            ds=sd[:,digit_mask];ds_directions=directions[:,digit_mask]
            arg=np.argmin(np.abs(ds),axis=1)
            group_min[:,side,digit]=ds[ids_frame,arg]
            group_abs[:,side,digit]=np.abs(ds[ids_frame,arg])
            group_direction[:,side,digit]=ds_directions[ids_frame,arg]
            if digit<5:
                for seg in range(1,5):
                    sm=digit_mask&(robot.points.segment[surface]==seg)
                    if sm.any():
                        link_min[:,side,digit,seg-1]=np.min(sd[:,sm],axis=1)
                        link_abs[:,side,digit,seg-1]=np.min(np.abs(sd[:,sm]),axis=1)
            else:palm_min[:,side]=np.min(ds,axis=1)
        near=group_abs[:,side]<=.005
        outside=near&(group_min[:,side]>=-1e-6)
        for d1 in range(6):
            for d2 in range(d1+1,6):
                dot=np.sum(group_direction[:,side,d1]*group_direction[:,side,d2],axis=1)
                opposed[:,side]|=near[:,d1]&near[:,d2]&(dot<=-.3)
                opposed_outside[:,side]|=outside[:,d1]&outside[:,d2]&(dot<=-.3)
                if d1==0 and d2<5:thumb_opposed[:,side]|=near[:,d1]&near[:,d2]&(dot<=-.3)
        wrist_body=robot.model.body('left_wrist_yaw_link' if side==0 else 'right_wrist_yaw_link').id
        wmask=robot.points.bodies[surface]==wrist_body
        if wmask.any():wrist_min[:,side]=np.min(sd[:,wmask],axis=1)
    tips=robot.tips.reshape(-1)
    tip_sd,_,_,_,tip_dir=obj.exact(po[:,tips],closest=True)
    tip_dir=tip_dir.reshape(n,2,5,3)
    cover=(1+np.einsum('tsi,tsfi->tsf',tip_dir[:,:,0],tip_dir[:,:,1:]))**2
    return {'hand_min':hand_min,'hand_abs':hand_abs,'wrist_min':wrist_min,'link_min':link_min,'link_abs':link_abs,
            'palm_min':palm_min,'group_signed':group_min,'group_abs':group_abs,'opposed':opposed,
            'opposed_outside':opposed_outside,'thumb_opposed':thumb_opposed,'cover':cover,
            'uncertain_count':uncertain_count,'floor_min':np.min(p[:,surface,2],axis=1),
            'landmarks':p[:,robot.landmarks],'base_axes':p[:,robot.base_axes]}


def summarize_geometry(measured,labels,grasp_mask=None,reference_near=None):
    if grasp_mask is None:grasp_mask=labels
    output={}
    for name,mask in [('labelled',labels),('grasp',grasp_mask),('all',np.ones_like(labels,bool))]:
        rows=[]
        for side,s in enumerate(SIDES):
            gate=mask[:,side];count=int(gate.sum())
            if not count:
                rows.append({'side':s,'frames':0});continue
            signed=measured['hand_min'][gate,side];absolute=measured['hand_abs'][gate,side]
            row={'side':s,'frames':count,'within5mm_count':int(np.sum(absolute<=.005)),
                 'farther1cm_count':int(np.sum(absolute>.01)),
                 'penetration1mm_count':int(np.sum(signed<-.001)),
                 'penetration2mm_count':int(np.sum(signed<-.002)),
                 'penetration5mm_count':int(np.sum(signed<-.005)),
                 'opposition_count':int(np.sum(measured['opposed'][gate,side])),
                 'outside_opposition_count':int(np.sum(measured['opposed_outside'][gate,side])),
                 'thumb_opposition_count':int(np.sum(measured['thumb_opposed'][gate,side])),
                 'two_groups_within5mm_count':int(np.sum(np.sum(measured['group_abs'][gate,side]<=.005,axis=1)>=2)),
                 'min_signed_m':float(np.min(signed)),
                 'median_absolute_gap_m':float(np.median(absolute)),
                 'uncertain_sample_frames':int(np.sum(measured['uncertain_count'][gate,side]>0)),
                 'mean_cover_residual':float(np.mean(measured['cover'][gate,side]))}
            rows.append(row)
        output[name]=rows
    if reference_near is not None:
        retained=(measured['hand_abs']<=.02)&reference_near
        output['contact_retention']={'input_near_frames':int(reference_near.sum()),'retained_frames':int(retained.sum()),
                                     'fraction':float(retained.sum()/max(1,reference_near.sum()))}
    output['floor']={'min_clearance_m':float(np.min(measured['floor_min'])),
                     'frames_below_minus2mm':int(np.sum(measured['floor_min']<-.002-1e-6))}
    return output


def motion_summary(robot,body,fingers,hz):
    arm_idx=[i for i,n in enumerate(robot.body_names) if any(w in n for w in ('shoulder','elbow','wrist'))]
    return {'arms':temporal(body[:,arm_idx],hz),'fingers':temporal(np.concatenate([fingers[s] for s in SIDES],axis=1),hz),
            'limits':limit_metrics(body,fingers,robot,hz)}


def aggregate(records):
    completed=[r for r in records if r.get('status')=='completed']
    result={'clips_expected':len(records),'clips_completed':len(completed),
            'failures':[{'clip_id':r['clip_id'],'error':r.get('error')} for r in records if r.get('status')!='completed'],
            'variants':{},'pass_acceptance':{}}
    for name in ('original','v9','v10'):
        out={}
        for gate in ('labelled','grasp','all'):
            rows=[s for r in completed for s in r['comparisons'][name]['geometry'][gate] if s['frames']]
            count=sum(s['frames'] for s in rows)
            item={'hand_frames':count}
            for metric in ('within5mm','farther1cm','penetration1mm','penetration2mm','penetration5mm','opposition','outside_opposition','thumb_opposition','two_groups_within5mm'):
                total=sum(s[metric+'_count'] for s in rows);item[metric+'_count']=total;item[metric+'_fraction']=total/max(1,count)
            out[gate]=item
        for hz in (30,50):
            entry={}
            for group in ('arms','fingers'):
                values=[r['comparisons'][name]['motion'][str(hz)][group] for r in completed]
                entry[group]={k+'_median':float(np.median([v[k] for v in values])) if values else None
                              for k in ('acc_rms_rad_s2','jerk_rms_rad_s3','reversals_per_joint_s','adjacent_velocity_reversal_fraction')}
                entry[group]['position_violation_count']=sum(r['comparisons'][name]['motion'][str(hz)]['limits']['body' if group=='arms' else 'fingers']['position_violation_count'] for r in completed)
                entry[group]['velocity_violation_count']=sum(r['comparisons'][name]['motion'][str(hz)]['limits']['body' if group=='arms' else 'fingers']['velocity_violation_count'] for r in completed)
            out[str(hz)]=entry
        retained=[r['comparisons'][name]['geometry']['contact_retention'] for r in completed]
        n=sum(v['input_near_frames'] for v in retained);k=sum(v['retained_frames'] for v in retained)
        out['contact_retention']={'reference_near_frames':n,'retained_frames':k,'fraction':k/max(1,n)}
        result['variants'][name]=out
    for name in ('repair','smoothing'):
        result['pass_acceptance'][name]={'accepted':sum(r['optimization'][name]['accepted'] for r in completed),'total':len(completed)}
    runtimes=np.array([r['runtime_s'] for r in completed])
    result['runtime_s']={k:float(v) for k,v in [('median',np.median(runtimes) if len(runtimes) else 0),('p95',np.quantile(runtimes,.95) if len(runtimes) else 0),('max',max(runtimes,default=0)),('sum',runtimes.sum())]}
    if completed:
        v9=result['variants']['v9'];v10=result['variants']['v10']
        quality=(v10['grasp']['opposition_fraction']>v9['grasp']['opposition_fraction']+.001
                 and v10['labelled']['within5mm_fraction']>=v9['labelled']['within5mm_fraction']-.005
                 and v10['labelled']['penetration1mm_fraction']<=v9['labelled']['penetration1mm_fraction']+.001
                 and v10['labelled']['penetration5mm_fraction']<=v9['labelled']['penetration5mm_fraction']+.001
                 and v10['contact_retention']['fraction']>=v9['contact_retention']['fraction']-.005)
        smooth=all(v10[str(hz)][group][metric+'_median']<=v9[str(hz)][group][metric+'_median']*1.05+1e-7
                   for hz in (30,50) for group in ('arms','fingers') for metric in ('acc_rms_rad_s2','jerk_rms_rad_s3','reversals_per_joint_s'))
        result['decision']={'quality_better':quality,'smoothness_preserved':smooth,
                            'ready':bool(quality and smooth and len(completed)==len(records)),
                            'rule':'opposition improves >0.1 pp; contact and retention lose <=0.5 pp; penetration grows <=0.1 pp; median arm/finger acc/jerk/reversals grow <=5% at both rates; complete coverage'}
    return result
