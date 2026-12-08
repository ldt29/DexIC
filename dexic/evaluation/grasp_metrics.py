"""Vectorized physical grasp metrics. No simulator dependency; torch CPU/CUDA.
Normals point from robot/ground towards the active object. Force threshold is
per contact (>1N), never a sum of subthreshold collisions. Deepest link wins.
"""
import re
import torch
FINGERS=('thumb','index','middle','ring','pinky')
SOURCES=('fingers','palm','wrist','forearm','upperarm','torso','legs','ground','other_objects','unknown')
def classify(path):
    if '/Object' in path:return 8,-1,-1
    hand=None
    for x in path.split('/'):
        m=re.fullmatch(r'([LR])_(thumb|index|middle|ring|pinky)_(proximal_base|proximal|intermediate|distal|tip)',x)
        if m:hand=(0,0 if m[1]=='L' else 1,FINGERS.index(m[2]))
        m=re.fullmatch(r'dex5_(left|right)_Link_([1-5])([1-4])([LR])',x)
        if m:hand=(0,0 if m[1]=='left' else 1,int(m[2])-1)
        if x in ('L_hand_base_link','R_hand_base_link','dex5_left_base_link00L','dex5_right_base_link00'):
            hand=(1,0 if x.startswith('L_') or 'left' in x else 1,-1)
    if hand:return hand
    p=path.lower()
    if '/Robot/' not in path and 'Robot_Geometry' not in path:return (7 if any(s in p for s in ('ground','plane','floor')) else 9),-1,-1
    for token,source in [('wrist_',2),('elbow_',3),('shoulder_',4),('hip_',6),('knee_',6),('ankle_',6)]:
        if token in p:return source,-1,-1
    return 5,-1,-1

def compute(world,source,side,finger,normal,force_world,force_normal,depth,valid,nworld):
    """One row per contact, including ground/body. Exact any-pair opposition.
    Per-world segmented cosine extrema avoid quadratic global contact matrices.
    """
    dev=world.device;dtype=force_world.dtype;w=world.clamp(0,nworld-1)
    valid=valid&(world>=0)&(world<nworld)
    geometric=(world>=0)&(world<nworld)
    hand=(source<=1)&geometric
    hit=hand&valid&(force_normal>1)
    mag=force_world.norm(dim=-1)*valid
    upward=force_world[:,2].clamp_min(0)*valid
    src=torch.zeros(nworld,len(SOURCES),device=dev,dtype=dtype)
    ups=src.clone();idx=w*len(SOURCES)+source.clamp(0,len(SOURCES)-1)
    src.view(-1).scatter_add_(0,idx,mag);ups.view(-1).scatter_add_(0,idx,upward)
    single=torch.zeros(nworld,2,device=dev,dtype=torch.bool)
    bilateral=torch.zeros(nworld,device=dev,dtype=torch.bool)
    active=torch.zeros(nworld,2,5,device=dev,dtype=dtype)
    for s in range(2):
        for f in range(5):
            mask=hit&(side==s)&(finger==f)
            active[:,s,f].scatter_add_(0,w,mask.to(dtype))
    ids=torch.where(hit)[0]
    if ids.numel():
        order=torch.argsort(w[ids]);ids=ids[order];ww=w[ids]
        counts=torch.bincount(ww,minlength=nworld);width=int(counts.max())
        starts=torch.cumsum(counts,0)-counts
        rank=torch.arange(len(ids),device=dev)-starts[ww]
        normals=torch.zeros(nworld,width,3,device=dev,dtype=dtype)
        fingers=torch.full((nworld,width),-2,device=dev,dtype=torch.long)
        sides=torch.full_like(fingers,-2)
        normals[ww,rank]=normal[ids];fingers[ww,rank]=finger[ids];sides[ww,rank]=side[ids]
        cos=normals@normals.transpose(-1,-2)
        same=(sides[:,:,None]==sides[:,None,:])&(sides[:,:,None]>=0)
        thumb=(fingers[:,:,None]==0)&(fingers[:,None,:]>0)
        for s in range(2):single[:,s]=((cos < -1e-7)&same&thumb&(sides[:,:,None]==s)).any(-1).any(-1)
        different=(sides[:,:,None]>=0)&(sides[:,None,:]>=0)&~same
        bilateral=((cos < -.5-1e-7)&different).any(-1).any(-1)
    multi=(active>0).sum(-1)>=2
    single&=multi
    opposed=single.any(-1)|bilateral
    pen=torch.zeros(nworld,device=dev,dtype=dtype)
    pen.scatter_reduce_(0,w,torch.where(hand,depth.clamp_min(0),0),reduce='amax',include_self=True)
    share=src[:,:2].sum(-1)/src.sum(-1).clamp_min(1e-12)
    return dict(opposed=opposed,same_hand=single,multi=multi,bilateral=bilateral,
                finger_palm_force_fraction=share,source_force_N=src,source_up_N=ups,
                finger_palm_positive_vertical_fraction=ups[:,:2].sum(-1)/ups.sum(-1).clamp_min(1e-12),
                arm_body_positive_vertical_fraction=ups[:,2:7].sum(-1)/ups.sum(-1).clamp_min(1e-12),
                penetration_m=pen,contact=torch.zeros(nworld,device=dev,dtype=torch.int32).scatter_reduce_(0,w,hit.int(),reduce='amax',include_self=True).bool(),
                reward=opposed.to(dtype)*share)

def grade_a(samples,eligible,strict_success,complete_substeps=True):
    """Q's current uniform thresholds; R bilateral requirement is stricter (120°).
    caller supplies lifted visual-mesh bottom >.02m; ground interactions use
    reference-labelled interaction samples and explicitly report that scope.
    """
    mask=eligible.bool();n=int(mask.sum());contact=samples['contact'].bool();grasp=contact|mask
    src=samples['source_force_N'][mask].sum(0);up=samples['source_up_N'][mask].sum(0)
    opposed=float(samples['opposed'][mask].float().mean()) if n else None
    load=float(up[:2].sum()/up.sum().clamp_min(1e-12)) if n else None
    nonhand=float(up[2:7].sum()/up.sum().clamp_min(1e-12)) if n else None
    penetration=float(samples['penetration_m'][grasp].max()) if bool(grasp.any()) else 0.
    checks=dict(eligible_samples=n>0,opposed_ge80pct=n>0 and opposed>=.8,
                finger_palm_vertical_ge80pct=n>0 and load>=.8,
                arm_body_vertical_le10pct=n>0 and nonhand<=.1,
                penetration_lt5mm=penetration<.005-1e-9,complete_substeps=complete_substeps)
    return dict(grade='A' if all(checks.values()) else 'B' if bool(contact.any()) else 'C',
        grade_a_success=bool(strict_success and all(checks.values())),strict_success=bool(strict_success),checks=checks,
        eligible_samples=n,any_opposed_grasp_fraction=opposed,finger_palm_positive_vertical_fraction=load,
        arm_body_positive_vertical_fraction=nonhand,hand_object_max_penetration_m=penetration,
        finger_palm_force_fraction=float(src[:2].sum()/src.sum().clamp_min(1e-12)) if n else None)
