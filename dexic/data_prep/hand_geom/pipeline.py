from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from . import VERSION
from .common import *
from .geometry import ObjectGeometry,RobotKinematics,quat_matrix
from .metrics import measure_geometry,motion_summary,summarize_geometry
from .optimizer import Settings,optimize

_ROBOT=None
_OBJECTS={}


def fingerprint(settings):
    h=hashlib.sha256(json.dumps(asdict(settings),sort_keys=True).encode())
    import cvxpy
    h.update(json.dumps(cvxpy.installed_solvers()).encode())
    h.update(sha256(ROBOT).encode());h.update(sha256(LIMITS).encode())
    for path in sorted(Path(__file__).parent.glob('*.py')):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()


def get_resources(source,settings):
    global _ROBOT
    if _ROBOT is None:
        _ROBOT=RobotKinematics(source,settings.surface_samples_per_link,settings.palm_samples)
    else:
        for side in SIDES:
            if _ROBOT.finger_names[side]!=source[f'dex5_{side}_finger_joint_names'].astype(str).tolist():
                raise ValueError('inconsistent original canonical finger names')
    path=ROOT/str(source['mesh_path'].item());scale=float(source['object_mesh_scale'])
    cache_key=(str(path),scale)
    if cache_key not in _OBJECTS:
        if len(_OBJECTS)>=8:_OBJECTS.pop(next(iter(_OBJECTS)))
        _OBJECTS[cache_key]=ObjectGeometry(path,scale)
    return _ROBOT,_OBJECTS[cache_key]


def baseline_v9(row,original):
    path=DATA/'train_supported_v189/snapshots/v001/references'/f"{row['clip_id']}.npz"
    arrays=dict(original)
    needed=['h2_dof_optimized_joint_names','h2_dof_names']
    for hz in (30,50):
        needed += [f'h2_dof_pos_optimized_{hz}hz',f'h2_dof_pos_{hz}hz',f'h2_root_pos_optimized_{hz}hz',
                   f'h2_root_pos_{hz}hz',f'h2_root_quat_wxyz_{hz}hz',f'object_pos_{hz}hz',f'object_quat_wxyz_{hz}hz']
        needed += [f'dex5_{s}_finger_angles_{hz}hz' for s in SIDES]
    needed += [f'dex5_{s}_finger_joint_names' for s in SIDES]
    with np.load(path,allow_pickle=False) as z:
        for k in needed:
            if k in z:arrays[k]=z[k]
    # The actual final v189 snapshot already includes the common lift and root
    # composition; its v9 arm/finger arrays are checked against the raw layer.
    return arrays,path


def decode_arrays(robot,x,original):
    result=dict(original)
    n50=len(original['h2_dof_pos_50hz'])
    x50=interpolate(x,n50)
    for hz,values in ((30,x),(50,x50)):
        body,fingers=robot.decode(values,original,hz)
        result[f'h2_dof_pos_optimized_{hz}hz']=body.astype(np.float32)
        result[f'h2_root_pos_optimized_{hz}hz']=result[f'h2_root_pos_{hz}hz'].copy()
        for side in SIDES:result[f'dex5_{side}_finger_angles_{hz}hz']=fingers[side].astype(np.float32)
        active=[n for s in SIDES for n in robot.finger_names[s] if n not in robot.couplings]
        result[f'dex5_active_joint_pos_{hz}hz']=np.stack([values[:,robot.variable_names.index(n)] for n in active],axis=1).astype(np.float32)
    result['h2_dof_optimized_joint_names']=original['h2_dof_names'].copy()
    result['dex5_active_joint_names']=np.asarray(active)
    # Hash the affine law used here; this is intentionally not an unrelated action contract.
    result['dex5_active_action_contract_sha256']=np.asarray(hashlib.sha256(json.dumps(robot.couplings,sort_keys=True).encode()).hexdigest())
    return result,x50


def legacy_schema(result,original,robot,measured,original_measured,switches,report,runtime):
    """v174-compatible keys; unavailable historical diagnostics stay explicit NaN."""
    t30=len(original['h2_dof_pos_30hz']);t50=len(original['h2_dof_pos_50hz'])
    flags=contact_mask(original,50)
    active30=np.any(switches,axis=-1);active50=sample_nearest(active30,t50)
    near=measured['hand_abs']<=.02
    for hz,mask in ((30,active30),(50,active50)):
        result[f'dex5_finger_optimized_mask_{hz}hz']=mask
        result[f'v174_contact_supervision_weight_{hz}hz']=contact_mask(original,hz).astype(np.float32)
        result[f'v174_contact_supervised_mask_{hz}hz']=contact_mask(original,hz)
        result[f'v174_root_offset_delta_{hz}hz']=np.zeros((len(mask),3),np.float32)
    result.update({
        'finger_source':np.asarray('optimized'),'finger_source_detail':np.asarray('InterMimicGen appendix B from original neutral import; v191'),
        'optimizer_status':np.asarray('completed'),'optimizer_version':np.asarray(VERSION),'optimizer_stride':np.asarray(1),
        'optimizer_runtime_sec':np.asarray(runtime),'optimizer_failure_reason':np.asarray(''),
        'hand_feasible_50hz':near&(measured['hand_min']>=-.002),
        'arm_ik_failed_50hz':np.zeros((t50,2),bool),'arm_body_collision_rejected_50hz':np.zeros((t50,2),bool),
        'hand_min_sdf_m_50hz':measured['hand_min'].astype(np.float32),'wrist_min_sdf_m_50hz':measured['wrist_min'].astype(np.float32),
        'palm_contact_50hz':np.stack((flags,measured['hand_abs']<=.005),axis=-1),
        'palm_target_residual_m_50hz':np.full((t50,2),np.nan,np.float32),
        'target_unreachable_50hz':flags&~near,
        'arm_body_collision_count_50hz':np.full(t50,-1,np.int32),
        'target_projection_distance_m_50hz':np.full((t50,2),np.nan,np.float32),
        'target_projection_limit_m':np.full(2,np.nan,np.float32),
        'target_projection_rejected_50hz':np.zeros((t50,2),bool),'v149_projection_metadata_complete':np.asarray(False),
        'v164_hand_contact_flags_50hz':flags,'v164_finger_link_names':np.asarray(['proximal','middle','distal','tip']),
        'v164_finger_names':np.asarray(['thumb','index','middle','ring','pinky']),
        'v164_finger_link_min_sdf_50hz':measured['link_min'].astype(np.float32),
        'v164_finger_link_min_abs_sdf_50hz':measured['link_abs'].astype(np.float32),
        'v164_palm_min_sdf_50hz':measured['palm_min'].astype(np.float32),
        'v164_thumb_opposition_50hz':measured['thumb_opposed'],
        'v164_sdf_uncertain_sample_count_50hz':measured['uncertain_count'].astype(np.int16),
        'v164_interfinger_min_separation_50hz':np.full((t50,2),np.nan,np.float32),
        'v164_wrist_mesh_min_sdf_50hz':measured['wrist_min'].astype(np.float32),
        'v174_waist_offset_delta_30hz':np.stack([result['h2_dof_pos_optimized_30hz'][:,robot.body_names.index(n)]-original['h2_dof_pos_30hz'][:,robot.body_names.index(n)] for n in ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')],axis=1),
        'v174_waist_offset_joint_names':np.asarray(['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']),
        'v174_scene_lift_delta_m':np.asarray(0.,np.float32),'v174_clearance_repair_extra_root_raise_m':np.asarray(0.,np.float32),
        'v174_root_displacement_limit_m':np.asarray(0.,np.float32),'v174_contact_original_mask_50hz':flags,
        'v174_post_reach_palm_residual_50hz':np.full((t50,2),np.nan,np.float32),
        'v174_fallback_to_v164':np.asarray(False),'v174_fallback_reason_json':np.asarray('[]'),
        'v191_grasp_intent_mask_30hz':contact_mask(original,30),'v191_grasp_intent_mask_50hz':flags,
        'v191_opposition_pair_active_30hz':switches,'v191_opposition_pair_active_50hz':sample_nearest(switches,t50),
        'v191_hand_min_absolute_sdf_m_50hz':measured['hand_abs'].astype(np.float32),
        'v191_group_min_absolute_sdf_m_50hz':measured['group_abs'].astype(np.float32),
        'v191_group_nearest_signed_sdf_m_50hz':measured['group_signed'].astype(np.float32),
        'v191_opposing_groups_within5mm_50hz':measured['opposed'],
        'v191_opposing_groups_outside0to5mm_50hz':measured['opposed_outside'],
    })
    for k,shape in [('finger_link_min_sdf',(t50,2,5,4)),('finger_link_min_abs_sdf',(t50,2,5,4)),
                    ('palm_min_sdf',(t50,2)),('interfinger_min_separation',(t50,2)),('wrist_mesh_min_sdf',(t50,2))]:
        result[f'v164_{k}_v149_50hz']=np.full(shape,np.nan,np.float32)
    result['v164_thumb_opposition_v149_50hz']=np.zeros((t50,2),bool)
    # Actual object-frame wrist/base displacement from the neutral original.
    b=original_measured['base_axes'];a=measured['base_axes']
    delta=np.zeros((t50,2,6))
    objrot=quat_matrix(result['object_quat_wxyz_50hz'])
    for s in range(2):
        delta[:,s,:3]=np.einsum('ti,tij->tj',a[:,s,0]-b[:,s,0],objrot)
        rb=np.transpose((b[:,s,1:]-b[:,s,:1])/.02,(0,2,1))
        ra=np.transpose((a[:,s,1:]-a[:,s,:1])/.02,(0,2,1))
        rel=np.einsum('tji,tjk,tlk,tlm->tim',objrot,ra,rb,objrot)
        delta[:,s,3:]=Rotation.from_matrix(rel).as_rotvec()
    result['wrist_delta_6d_50hz']=delta.astype(np.float32)
    result['wrist_requested_delta_6d_50hz']=delta.astype(np.float32)
    result['wrist_displacement_m_50hz']=np.linalg.norm(a[:,:,0]-b[:,:,0],axis=-1).astype(np.float32)
    result['v164_wrist_displacement_vs_v149_50hz']=np.full((t50,2),np.nan,np.float32)
    arms=[n for s in SIDES for n in robot.body_names if n.startswith(s+'_') and any(w in n for w in ('shoulder','elbow','wrist'))]
    result['arm_joint_names']=np.asarray(arms)
    result['arm_joint_pos_50hz']=result['h2_dof_pos_optimized_50hz'][:,[robot.body_names.index(n) for n in arms]]
    compact={'method':VERSION,'source':'original_import','legacy_v149_diagnostics':'not_applicable_NaN',
             'stage1_frame_status_counts':report['stage1']['frame_status_counts'],
             'repair_accepted':report['repair']['accepted'],'smoothing_accepted':report['smoothing']['accepted'],
             'full_report':'artifacts/intermimicgen-hand-v191/<phase>/records/<clip_hash>.json'}
    for k in ('optimizer_metrics_json','optimizer_summary_json','v164_summary_json','v164_optimization_report_json',
              'v174_motion_metrics_json','v174_upper_body_reachability_report_json','v164_wrist_ik_report_json',
              'v164_contact_segment_summary_json'):
        result[k]=np.asarray(json.dumps(compact,separators=(',',':')))
    # Real source targets are never projected or dropped. Compute residuals to
    # the hand base for continuity with consumers, and label this in metadata.
    names=result['contact_link_names'].astype(str).tolist()
    target=result['contact_targets_object_50hz']
    for s,side in enumerate(SIDES):
        if f'{side}_palm_pad' in names:
            tar=target[:,names.index(f'{side}_palm_pad')]
            current=np.einsum('ti,tij->tj',a[:,s,0]-result['object_pos_50hz'],objrot)
            result['palm_target_residual_m_50hz'][:,s]=np.linalg.norm(current-tar,axis=1)
    result['v174_post_reach_palm_residual_50hz']=result['palm_target_residual_m_50hz'].copy()
    return result


def process_clip(row,settings_dict,phase,output_root,run_fingerprint):
    settings=Settings(**settings_dict)
    clip_id=row['clip_id'];clip_key=key(clip_id);started=time.monotonic()
    local=LOCAL/phase;local.mkdir(parents=True,exist_ok=True)
    progress_path=local/'workers'/f'{clip_key}.json'
    last_progress=[0.]
    def progress(stage,current,total):
        if time.monotonic()-last_progress[0]>5 or current==total:
            atomic_json(progress_path,{'clip_id':clip_id,'pid':os.getpid(),'time':now(),'stage':stage,'current':current,'total':total,'elapsed_s':time.monotonic()-started})
            last_progress[0]=time.monotonic()
    try:
        source=load_original(row);robot,obj=get_resources(source,settings)
        progress('loaded',1,1)
        x,switches,report=optimize(robot,obj,source,contact_mask(source),settings,progress)
        candidate,x50=decode_arrays(robot,x,source)
        progress('evaluation',0,3)
        original_x=robot.source_variables(source,50)
        original_geometry=measure_geometry(robot,obj,source,original_x)
        progress('evaluation',1,3)
        v9,v9_path=baseline_v9(row,source)
        v9_x=robot.source_variables(v9,50,optimized=True)
        v9_geometry=measure_geometry(robot,obj,v9,v9_x,optimized=True)
        progress('evaluation',2,3)
        measured=measure_geometry(robot,obj,candidate,x50,optimized=True)
        comparisons={}
        for name,arrays,geometry,optimized in (('original',source,original_geometry,False),('v9',v9,v9_geometry,True),('v10',candidate,measured,True)):
            motions={}
            for hz in (30,50):
                body=arrays[f'h2_dof_pos_optimized_{hz}hz'] if optimized else arrays[f'h2_dof_pos_{hz}hz']
                fingers={s:arrays[f'dex5_{s}_finger_angles_{hz}hz'] for s in SIDES}
                motions[str(hz)]=motion_summary(robot,body,fingers,hz)
            comparisons[name]={'geometry':summarize_geometry(geometry,contact_mask(source,50),reference_near=original_geometry['hand_abs']<=.015),'motion':motions}
        runtime=time.monotonic()-started
        candidate=legacy_schema(candidate,source,robot,measured,original_geometry,switches,report,runtime)
        candidate['v191_run_fingerprint']=np.asarray(run_fingerprint)
        candidate['v191_original_npz_sha256']=np.asarray(sha256(original_path(row)))
        candidate['v191_settings_json']=np.asarray(json.dumps(asdict(settings),sort_keys=True))
        output=Path(output_root)/f'{clip_id}.npz'
        atomic_npz(output,candidate)
        record={'clip_id':clip_id,'dataset':row['dataset'],'object':str(source['object'].item()),'status':'completed',
                'finished_at':now(),'run_fingerprint':run_fingerprint,'input_path':str(original_path(row).relative_to(ROOT)),
                'input_sha256':str(candidate['v191_original_npz_sha256'].item()),'output_path':str(output.relative_to(ROOT)),
                'output_sha256':sha256(output),'baseline_v9_path':str(v9_path.relative_to(ROOT)),'baseline_v9_sha256':sha256(v9_path),
                'baseline_raw_v9_path':str((DATA/'hand_opt_v9'/f'{clip_id}.npz').relative_to(ROOT)),
                'root_lift_v171_m':lift_for(clip_id),'runtime_s':time.monotonic()-started,'optimization':report,
                'comparisons':comparisons,'mesh_sha256':obj.digest,'mesh_watertight':obj.watertight,
                'surface_points':int(np.sum(robot.points.category==2)),'sdf_grid_available':obj.grid is not None,
                'output_key_count':len(candidate),'canonical_finger_order':True,'object_fixed_after_lift':True,
                'pid':os.getpid()}
        atomic_json(ART/phase/'records'/f'{clip_key}.json',record)
        progress('completed',1,1)
        return record
    except BaseException as exc:
        record={'clip_id':clip_id,'dataset':row.get('dataset'),'status':'failed','finished_at':now(),
                'run_fingerprint':run_fingerprint,'runtime_s':time.monotonic()-started,'error':repr(exc),'traceback':traceback.format_exc()}
        atomic_json(local/'failures'/f'{clip_key}.json',record)
        atomic_json(ART/phase/'failures'/f'{clip_key}.json',record)
        return record
