from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import time

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay, QhullError

from .geometry import capsule_distances, object_frame, quat_matrix


@dataclass(frozen=True)
class Settings:
    coarse_iterations: int = 8
    coarse_feasibility_restore: bool = True
    trust_radius_rad: float = .35
    arm_bound_rad: float = .5
    waist_bound_rad: float = .15
    repair_steps: int = 300
    smoothing_steps: int = 400
    projection_steps: int = 60
    repair_lr: float = .012
    smoothing_lr: float = .006
    fidelity_repair: float = 1.
    contact_keep_repair: float = 20.
    jump_joint_rad: float = .25
    jump_hand_m: float = .04
    contact_input_band_m: float = .015
    opposition_hold_frames: int = 15
    coarse_collision_tolerance_m: float = .00025
    acceptance_jerk_margin_rad: float = 1e-5
    surface_samples_per_link: int = 8
    palm_samples: int = 32
    # Retry step scale is not specified by the paper; complete trajectories
    # are retried by convex damping, with all acceptance checks repeated.
    acceptance_damping: tuple = (1., .5, .25)


def interaction_laplacian(vertices):
    """Inverse-distance graph Laplacian over a tetrahedral interaction mesh."""
    n=len(vertices)
    adjacency=np.zeros((n,n),bool)
    try:
        tetra=Delaunay(vertices,qhull_options="QJ").simplices
        for i in range(4):
            for j in range(i):
                adjacency[tetra[:,i],tetra[:,j]]=True
                adjacency[tetra[:,j],tetra[:,i]]=True
    except QhullError:
        d=np.linalg.norm(vertices[:,None]-vertices[None,:],axis=-1)
        np.fill_diagonal(d,np.inf)
        for i in range(n):adjacency[i,np.argsort(d[i])[:6]]=True
        adjacency|=adjacency.T
    distances=np.linalg.norm(vertices[:,None]-vertices[None,:],axis=-1)
    weights=adjacency/np.maximum(distances,1e-5)
    weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-12)
    return np.eye(n)-weights


def solver_step(hessian, gradient, collision_jac, collision_rhs, lower, upper, trust, counters):
    """Try the appendix-B order; only a checked feasible conic step survives."""
    dim=len(gradient)
    eye=sp.eye(dim,format="csc")
    a=sp.vstack((eye,-eye,sp.csc_matrix(-collision_jac)),format="csc")
    b=np.r_[upper,-lower,-collision_rhs]
    cones=[clarabel.NonnegativeConeT(len(b))]
    a_soc=sp.vstack((sp.csc_matrix((1,dim)),-eye),format="csc")
    a=sp.vstack((a,a_soc),format="csc");b=np.r_[b,trust,np.zeros(dim)]
    cones.append(clarabel.SecondOrderConeT(dim+1))
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=100
    settings.tol_feas=1e-7;settings.tol_gap_abs=1e-7;settings.tol_gap_rel=1e-7
    settings.max_threads=1
    counters['MOSEK_skipped_no_license']+=1
    try:
        result=clarabel.DefaultSolver(sp.triu(sp.csc_matrix(hessian)).tocsc(),gradient,a,b,cones,settings).solve()
        step=np.asarray(result.x)
        feasible=(str(result.status) in ('Solved','AlmostSolved') and np.isfinite(step).all()
                  and np.max(step-upper,initial=0)<2e-5 and np.max(lower-step,initial=0)<2e-5
                  and np.min(collision_jac@step-collision_rhs,initial=0)>-2e-5
                  and np.linalg.norm(step)<=trust+2e-5)
        counters['CLARABEL_'+str(result.status)]+=1
        if feasible:return step,'CLARABEL'
    except Exception as exc:
        counters['CLARABEL_exception_'+type(exc).__name__]+=1
    import cvxpy as cp
    installed=set(cp.installed_solvers())
    for name,box in [('ECOS',False),('CVXOPT',False),('OSQP',False),('SCS',False),
                     ('CLARABEL',True),('OSQP',True),('SCS',True)]:
        label=name+('_box' if box else '')
        if name not in installed:
            counters[label+'_unavailable']+=1;continue
        if name=='OSQP' and not box:
            counters[label+'_cannot_solve_SOC']+=1;continue
        x=cp.Variable(dim)
        constraints=[x>=lower,x<=upper]
        if len(collision_rhs):constraints.append(collision_jac@x>=collision_rhs)
        if box:constraints.extend([x>=-trust/math.sqrt(dim),x<=trust/math.sqrt(dim)])
        else:constraints.append(cp.norm(x,2)<=trust)
        problem=cp.Problem(cp.Minimize(.5*cp.quad_form(x,cp.psd_wrap(hessian))+gradient@x),constraints)
        try:
            options={'max_iters':5000} if name=='SCS' else {'max_iters':100} if name in ('ECOS','CVXOPT') else {}
            problem.solve(solver=name,verbose=False,**options)
            step=np.asarray(x.value).reshape(-1)
            feasible=(problem.status in ('optimal','optimal_inaccurate') and np.isfinite(step).all()
                      and np.max(step-upper,initial=0)<2e-5 and np.max(lower-step,initial=0)<2e-5
                      and np.min(collision_jac@step-collision_rhs,initial=0)>-2e-5
                      and np.linalg.norm(step)<=trust+2e-5)
            counters[label+'_'+str(problem.status)]+=1
            if feasible:return step,label
        except Exception as exc:counters[label+'_exception_'+type(exc).__name__]+=1
    return None,None


def one_frame_source(source,t):
    return {k:np.asarray(v)[t:t+1] for k,v in source.items()
            if k in ('h2_root_pos_30hz','h2_root_quat_wxyz_30hz','h2_dof_pos_30hz',
                     'object_pos_30hz','object_quat_wxyz_30hz')} | {'h2_dof_names':source['h2_dof_names']}


def opposition_update(distance,labels,active,hold,hold_frames=15):
    for side in range(2):
        for f in range(4):
            trigger=bool(labels[side] or (distance[side,0]<=.10 and distance[side,f+1]<=.10))
            if trigger:
                active[side,f]=True;hold[side,f]=hold_frames
            else:
                hold[side,f]=max(0,hold[side,f]-1)
                if hold[side,f]==0 and (distance[side,0]>.15 or distance[side,f+1]>.15):
                    active[side,f]=False
    return active,hold


def stage1(robot,obj,source,labels,settings,progress=None):
    started=time.monotonic();counters=Counter()
    original=robot.source_variables(source);xout=original.copy()
    variable_body=~robot.hand_variables
    bound=np.where(robot.waist_variables,settings.waist_bound_rad,settings.arm_bound_rad)
    lower=np.maximum(robot.lower[None,:],original-bound)
    upper=np.minimum(robot.upper[None,:],original+bound)
    lower[:,robot.hand_variables]=robot.lower[robot.hand_variables]
    upper[:,robot.hand_variables]=robot.upper[robot.hand_variables]
    active=np.zeros((2,4),bool);hold=np.zeros((2,4),int)
    switches=np.zeros((len(original),2,4),bool)
    frame_status=[];frame_iterations=[];warm_restores=0
    surface=np.flatnonzero(robot.points.category==2)
    lm=robot.landmarks;tips=robot.tips.reshape(-1)
    temporal_weights=np.where(robot.waist_variables,2.,1.)
    posture=np.array([.2 if n in ('waist_yaw_joint','waist_roll_joint') else 0. for n in robot.variable_names])
    for t in range(len(original)):
        frame=one_frame_source(source,t)
        origp,_,_=robot.fk(original[t:t+1],frame)
        origpo,rot=object_frame(origp,frame)
        original_sd,_,_=obj.exact(origpo[:,surface])
        # Inherited penetrations can be repaired later; do not make them worse.
        object_lower=np.minimum(-settings.coarse_collision_tolerance_m,original_sd[0])
        floor_lower=np.minimum(-.002,origp[0,surface,2])
        vertices=np.vstack((origp[0,lm],obj.surface@rot[0].T+frame['object_pos_30hz'][0]))
        lap=interaction_laplacian(vertices)
        reference=lap@vertices
        prev=original[t] if t==0 else xout[t-1]
        x=np.clip(prev,lower[t],upper[t])
        initialp,_,_=robot.fk(x[None],frame);initialpo,_=object_frame(initialp,frame)
        warm_sd,_,_=obj.exact(initialpo[:,surface])
        warm_feasible=(np.max(object_lower-warm_sd[0],initial=0)<=.0004 and
                       np.max(floor_lower-initialp[0,surface,2],initial=0)<=.0004)
        if settings.coarse_feasibility_restore and not warm_feasible:
            # Restore feasibility toward the always-available original import.
            # This changes only the SQP initialization, never its objective.
            warm=x.copy();origin=np.clip(original[t],lower[t],upper[t])
            for alpha in (.25,.5,.75,1.):
                trial=warm+alpha*(origin-warm)
                tp,_,_=robot.fk(trial[None],frame);tpo,_=object_frame(tp,frame)
                tsd,_,_=obj.exact(tpo[:,surface])
                if (np.max(object_lower-tsd[0],initial=0)<=.0004 and
                    np.max(floor_lower-tp[0,surface,2],initial=0)<=.0004):
                    x=trial;initialp=tp;initialpo=tpo;warm_feasible=True;warm_restores+=1;break
        dist,_,_=obj.exact(initialpo[:,tips])
        active,hold=opposition_update(np.abs(dist[0]).reshape(2,5),labels[t],active,hold,settings.opposition_hold_frames)
        switches[t]=active
        feasible_found=bool(warm_feasible);accepted_steps=0;last_obj=None
        for iteration in range(settings.coarse_iterations):
            p,axes,anchors=robot.fk(x[None],frame)
            po,rot=object_frame(p,frame)
            jac=robot.jacobian(p[0],axes[0],anchors[0])
            jaco=np.einsum('ij,njk->nik',rot[0].T,jac)
            verts=np.vstack((p[0,lm],vertices[len(lm):]))
            residual=(math.sqrt(10)*(lap@verts-reference)).reshape(-1)
            jr=(math.sqrt(10)*np.einsum('ij,jkd->ikd',lap[:,:len(lm)],jac[lm])).reshape(-1,robot.dim)
            _,_,_,cp,direction=obj.exact(po[:,tips],closest=True)
            direction=direction[0].reshape(2,5,3)
            delta=po[0,tips]-cp[0];norm=np.maximum(np.linalg.norm(delta,axis=-1),1e-5)
            dn=(np.eye(3)[None]-direction.reshape(10,3)[:,:,None]*direction.reshape(10,3)[:,None,:])/norm[:,None,None]
            jn=np.einsum('nij,njd->nid',dn,jaco[tips]).reshape(2,5,3,robot.dim)
            cover_r=[];cover_j=[]
            for s in range(2):
                for f in range(1,5):
                    if active[s,f-1]:
                        cover_r.append(math.sqrt(3)*max(1+direction[s,0]@direction[s,f],0.))
                        cover_j.append(math.sqrt(3)*(direction[s,f]@jn[s,0]+direction[s,0]@jn[s,f]))
            if cover_r:
                residual=np.r_[residual,cover_r];jr=np.vstack((jr,cover_j))
            hessian=2*(jr.T@jr+np.diag(temporal_weights+posture))+np.eye(robot.dim)*1e-7
            gradient=2*(jr.T@residual+temporal_weights*(x-prev)+posture*x)
            sd,normal,_=obj.exact(po[:,surface])
            sd,normal=sd[0],normal[0]
            jsd=np.einsum('ni,nid->nd',normal,jaco[surface])
            jfloor=jac[surface,2]
            near=(sd<.012)&(np.linalg.norm(jsd,axis=1)>1e-10)
            floor_near=(p[0,surface,2]<.012)&(np.linalg.norm(jfloor,axis=1)>1e-10)
            cj=np.vstack((jsd[near],jfloor[floor_near]))
            cr=np.r_[object_lower[near]-sd[near],floor_lower[floor_near]-p[0,surface,2][floor_near]]
            if settings.coarse_feasibility_restore:cr-=.0004
            step,solver=solver_step(hessian,gradient,cj,cr,lower[t]-x,upper[t]-x,settings.trust_radius_rad,counters)
            if step is None:break
            objective=float(residual@residual+np.sum(temporal_weights*(x-prev)**2)+np.sum(posture*x*x))
            # Check nonlinear collision feasibility before keeping a conic step.
            kept=False
            alphas=(1.,.5,.25,.125,.0625,.03125,.015625,.0078125) if settings.coarse_feasibility_restore else (1.,.5,.25,.125)
            for alpha in alphas:
                candidate=np.clip(x+alpha*step,lower[t],upper[t])
                cp2,_,_=robot.fk(candidate[None],frame);co,_=object_frame(cp2,frame)
                csd,_,_=obj.exact(co[:,surface])
                object_violation=float(np.max(object_lower-csd[0],initial=0))
                floor_violation=float(np.max(floor_lower-cp2[0,surface,2],initial=0))
                if object_violation<=.0004 and floor_violation<=.0004:
                    x=candidate;kept=True;feasible_found=True;accepted_steps+=1;break
            if not kept:
                counters['nonlinear_step_rejected']+=1;break
            if np.linalg.norm(alpha*step)<1e-4:break
            last_obj=objective
        if not feasible_found:
            # Original import remains the explicit failed-frame fallback; no v9 seed.
            x=np.clip(original[t],lower[t],upper[t])
            status='original_frame_no_feasible_step'
        else:status='feasible' if accepted_steps else 'feasible_warm_start'
        xout[t]=x;frame_status.append(status);frame_iterations.append(accepted_steps)
        if progress and (t%25==0 or t==len(original)-1):progress('stage1',t+1,len(original))
    report={'runtime_s':time.monotonic()-started,'frames':len(original),'frame_status_counts':dict(Counter(frame_status)),
            'solver_attempts':dict(counters),'mean_accepted_sqp_steps':float(np.mean(frame_iterations)),
            'max_accepted_sqp_steps':int(max(frame_iterations,default=0)),
            'root_and_legs_fixed':True,'arm_bound_rad':settings.arm_bound_rad,'waist_bound_rad':settings.waist_bound_rad,
            'active_pair_frames':int(switches.sum()),'frame_status':frame_status}
    report['warm_start_feasibility_restorations']=warm_restores
    return xout,switches,report


def difference_energy(x,order,weight):
    if len(x)<=order:return 0.,np.zeros_like(x)
    d=np.diff(x,n=order,axis=0)
    scale=2*weight/max(1,d.size)
    grad=np.zeros_like(x)
    for i in range(order+1):
        grad[i:i+len(d)]+=scale*((-1)**(order-i))*math.comb(order,i)*d
    return float(weight*np.mean(d*d)),grad


def surface_state(robot,obj,source,x,exact=True,keep_mask=None):
    p,a,c=robot.fk(x,source)
    po,rot=object_frame(p,source)
    ids=np.flatnonzero(robot.points.category==2)
    if exact:sd,normal,uncertain=obj.exact(po[:,ids])
    elif keep_mask is None:sd,normal,uncertain=obj.sample(po[:,ids])
    else:sd,normal,uncertain=obj.cleanup_sample(po[:,ids],keep_mask)
    return p,a,c,ids,sd,normal,rot,uncertain


def roughness(x):
    return float(np.mean(np.diff(x,n=3,axis=0)**2)) if len(x)>3 else 0.


def acceptance(robot,obj,source,before,after,which,settings,precomputed=None):
    checks={};repair=which=='repair'
    bp,_,_,surface,bsd,_,_,_=precomputed if precomputed is not None else surface_state(robot,obj,source,before)
    ap,_,_,_,asd,_,_,_=surface_state(robot,obj,source,after)
    finite=bool(np.isfinite(after).all())
    checks['finite']=finite
    diff=np.abs(after-before)
    checks['body_max_change_rad']=float(np.max(diff[:,~robot.hand_variables],initial=0))
    checks['body_rms_change_rad']=float(np.sqrt(np.mean(diff[:,~robot.hand_variables]**2)))
    checks['hand_max_change_rad']=float(np.max(diff[:,robot.hand_variables],initial=0))
    checks['joint_limits']=bool(np.all(after>=robot.lower-1e-7) and np.all(after<=robot.upper+1e-7))
    bpen=float(np.max(-bsd,initial=0));apen=float(np.max(-asd,initial=0))
    checks['object_penetration_before_m']=bpen;checks['object_penetration_after_m']=apen
    checks['penetration_growth_ok']=bool(apen<=bpen+(.003 if repair else .002)+1e-8)
    checks['repair_improvement_ok']=bool(not repair or bpen<=.003 or apen<=.003 or apen<=.75*bpen)
    hand_mask=robot.points.side[surface]>=0
    floor_b=float(np.max(-bp[:,surface,2],initial=0));floor_a=float(np.max(-ap[:,surface,2],initial=0))
    checks['floor_before_m']=floor_b;checks['floor_after_m']=floor_a
    checks['floor_growth_ok']=bool(floor_a<=(max(floor_b,.003)+.003 if repair else floor_b+.002)+1e-8)
    lm=robot.landmarks
    nonhand_lm=lm[:15]
    checks['nonhand_body_max_displacement_m']=float(np.max(np.linalg.norm(ap[:,nonhand_lm]-bp[:,nonhand_lm],axis=-1),initial=0))
    hand_lm=lm[15:]
    checks['hand_body_max_displacement_m']=float(np.max(np.linalg.norm(ap[:,hand_lm]-bp[:,hand_lm],axis=-1),initial=0))
    metrics={}
    for name,mask in [('body',~robot.hand_variables),('hand',robot.hand_variables)]:
        b=roughness(before[:,mask]);a=roughness(after[:,mask])
        metrics[name]={'before':b,'after':a,'ok':bool(a<=(3 if repair else 1.5)*b+settings.acceptance_jerk_margin_rad**2)}
    b=roughness(bp[:,lm]);a=roughness(ap[:,lm])
    metrics['landmarks']={'before':b,'after':a,'ok':bool(a<=(3 if repair else 1.5)*b+1e-10)}
    checks['jerk_metrics']=metrics
    checks['aggregate_jerk_ok']=bool(repair or sum(m['after'] for m in metrics.values())<=sum(m['before'] for m in metrics.values())+1e-10)
    retained=[]
    for side in range(2):
        ids=robot.points.side[surface]==side
        bnear=np.min(np.abs(bsd[:,ids]),axis=1)<=.015
        anear=np.min(np.abs(asd[:,ids]),axis=1)<=.02
        count=int(bnear.sum());fraction=float(np.mean(anear[bnear])) if count else 1.
        retained.append({'side':side,'input_contact_frames':count,'retained_fraction':fraction,
                         'ok':bool(count<5 or fraction>=(.5 if repair else .6))})
    checks['contact_retention']=retained
    bt=bp[:,robot.tips];at=ap[:,robot.tips]
    aperture_b=np.linalg.norm(bt[:,:,1:]-bt[:,:,:1],axis=-1)
    aperture_a=np.linalg.norm(at[:,:,1:]-at[:,:,:1],axis=-1)
    aperture_acc_b=float(np.sqrt(np.mean(np.diff(aperture_b,n=2,axis=0)**2))) if len(before)>2 else 0.
    aperture_acc_a=float(np.sqrt(np.mean(np.diff(aperture_a,n=2,axis=0)**2))) if len(before)>2 else 0.
    checks['aperture_acc_before_m_frame2']=aperture_acc_b
    checks['aperture_acc_after_m_frame2']=aperture_acc_a
    checks['aperture_acc_ok']=bool(repair or aperture_acc_a<=aperture_acc_b+.02)
    # Object and root are hard equalities. Quaternion errors are checked on
    # normalized optimization copies and original quaternions remain unchanged.
    checks['root_change_m']=0.;checks['object_change_m']=0.;checks['object_rotation_change_rad']=0.
    checks['quaternion_error_max']=float(max(np.max(np.abs(np.linalg.norm(source[k],axis=1)-1))
        for k in ('h2_root_quat_wxyz_30hz','object_quat_wxyz_30hz')))
    reasons=[]
    for name in ('finite','joint_limits','penetration_growth_ok','repair_improvement_ok','floor_growth_ok','aggregate_jerk_ok','aperture_acc_ok'):
        if not checks[name]:reasons.append(name)
    if checks['body_max_change_rad']>.5000001:reasons.append('body_max_change')
    if not repair and checks['body_rms_change_rad']>.0800001:reasons.append('body_rms_change')
    if checks['hand_max_change_rad']>1.5000001:reasons.append('hand_max_change')
    if checks['nonhand_body_max_displacement_m']>(.15 if repair else .12):reasons.append('nonhand_body_displacement')
    if not repair and checks['hand_body_max_displacement_m']>.20:reasons.append('hand_body_displacement')
    if checks['quaternion_error_max']>=1e-6:reasons.append('quaternion_norm')
    if not all(m['ok'] for m in metrics.values()):reasons.append('individual_jerk_growth')
    if not all(m['ok'] for m in retained):reasons.append('contact_retention')
    checks['accepted']=not reasons;checks['reasons']=reasons
    return checks


def stage2_pass(robot,obj,source,input_x,which,settings,progress=None):
    started=time.monotonic();repair=which=='repair'
    initial=surface_state(robot,obj,source,input_x)
    ip,_,_,surface,isd,_,_,_=initial
    x=input_x.copy()
    lower=np.maximum(robot.lower,input_x-np.where(robot.hand_variables,1.5,.5))
    upper=np.minimum(robot.upper,input_x+np.where(robot.hand_variables,1.5,.5))
    base_original=robot.source_variables(source)
    scene_bounds=np.where(robot.waist_variables,settings.waist_bound_rad,settings.arm_bound_rad)
    lower[:,~robot.hand_variables]=np.maximum(lower[:,~robot.hand_variables],base_original[:,~robot.hand_variables]-scene_bounds[~robot.hand_variables])
    upper[:,~robot.hand_variables]=np.minimum(upper[:,~robot.hand_variables],base_original[:,~robot.hand_variables]+scene_bounds[~robot.hand_variables])
    keep=np.abs(isd)<settings.contact_input_band_m
    base_contact=np.zeros((len(x),2),bool)
    for side in range(2):base_contact[:,side]=np.min(np.abs(isd[:,robot.points.side[surface]==side]),axis=1)<.015
    jumps=np.zeros(len(x),bool)
    if len(x)>1:
        jumps[1:] = np.max(np.abs(np.diff(input_x[:,robot.hand_variables],axis=0)),axis=1)>settings.jump_joint_rad
        jumps[1:] |= np.max(np.linalg.norm(np.diff(ip[:,robot.landmarks[15:]],axis=0),axis=-1),axis=1)>settings.jump_hand_m
    fidelity=np.where(jumps,.02,1.) if not repair else np.ones(len(x))
    original_self,*_=capsule_distances(ip,robot.self_pairs,robot.self_radii)
    exempt_overlap=np.minimum(original_self,0.)
    moment=np.zeros_like(x);variance=np.zeros_like(x)
    lr=settings.repair_lr if repair else settings.smoothing_lr
    steps=settings.repair_steps if repair else settings.smoothing_steps
    terms_last={};trace=[]
    # All derivative objectives use finite differences on the published 30 Hz
    # grid, in frame units. The paper does not specify derivative normalization.
    for iteration in range(steps):
        p,axis,anchor,surface,sd,normal,rot,uncertain=surface_state(robot,obj,source,x,exact=False,keep_mask=keep)
        gp=np.zeros_like(p);gx=np.zeros_like(x);terms={}
        n=max(1,sd.size)
        collision=np.maximum(.002-sd,0.)
        terms['object_collision']=float(3000*np.mean(collision**2))
        gsd=-6000*collision/n
        contact_excess=np.maximum(sd-.02,0.)*keep
        contact_weight=settings.contact_keep_repair if repair else 20.
        terms['contact_keep']=float(contact_weight*np.mean(contact_excess**2))
        gsd+=2*contact_weight*contact_excess/n
        gp[:,surface]+=np.einsum('tnj,tkj->tnk',gsd[...,None]*normal,rot)
        floor=np.maximum(-p[:,surface,2],0.)
        terms['floor']=float(3000*np.mean(floor**2))
        gp[:,surface,2]+=-6000*floor/n
        d=x-input_x
        fw=(settings.fidelity_repair if repair else 1.)
        terms['fidelity']=float(fw*np.mean(fidelity[:,None]*d*d))
        gx+=2*fw*fidelity[:,None]*d/max(1,x.size)
        for mask,w in ((robot.hand_variables,20. if repair else 80.),(~robot.hand_variables,20. if repair else 40.)):
            for order in (2,3):
                e,g=difference_energy(x[:,mask],order,w);terms[f'{"hand" if mask is robot.hand_variables else "body"}_d{order}']=e
                gx[:,mask]+=g
        if repair:
            e,g=difference_energy(d,2,800.);gx+=g;terms['edit_roughness']=e
        lm=robot.landmarks
        ld=p[:,lm]-ip[:,lm]
        terms['landmark_fidelity']=float(2*np.mean(ld**2));gp[:,lm]+=4*ld/max(1,ld.size)
        for order in ((2,) if repair else (2,3)):
            e,g=difference_energy(p[:,lm],order,2000. if repair else 1000.)
            gp[:,lm]+=g;terms[f'landmark_d{order}']=e
        if not repair:
            # Four base points encode position and all three orientation axes;
            # the object trajectory is fixed, so this is an object-relative lock.
            for side in range(2):
                ids=robot.base_axes[side]
                delta=(p[:,ids]-ip[:,ids])/.02
                gate=base_contact[:,side,None,None]
                terms[f'hand_pose_{side}']=float(.5*np.mean(gate*delta**2))
                gp[:,ids]+=gate*delta/(.02*max(1,delta.size))
        self_sd,direction,s,t=capsule_distances(p,robot.self_pairs,robot.self_radii)
        overlap=np.maximum(exempt_overlap-self_sd,0.)
        terms['new_self_collision']=float(300*np.mean(overlap**2))
        gs=-600*overlap/max(1,overlap.size)
        v=gs[...,None]*direction
        pair=robot.self_pairs
        # Pair incidence accumulation, including multiple pairs sharing a link.
        for col,coeff in ((0,1-s),(1,s),(2,-(1-t)),(3,-t)):
            for idx in np.unique(pair[:,col]):
                ids=pair[:,col]==idx
                gp[:,idx]+=(v[:,ids]*coeff[:,ids,None]).sum(axis=1)
        gx+=robot.vjp(p,axis,anchor,gp)
        if not np.isfinite(gx).all():raise FloatingPointError('nonfinite cleanup gradient')
        k=iteration+1
        moment=.9*moment+.1*gx;variance=.999*variance+.001*gx*gx
        update=(moment/(1-.9**k))/(np.sqrt(variance/(1-.999**k))+1e-8)
        x-=lr*update
        x=np.clip(x,lower,upper)
        terms_last=terms
        if iteration%50==0 or iteration==steps-1:
            trace.append({'iteration':iteration+1,'objective':float(sum(terms.values())),'terms':terms})
            if progress:progress(which,iteration+1,steps+settings.projection_steps)
    # Projection means projection, not additional unconstrained optimizer steps.
    # The affine coupling law is already folded into these driving-joint boxes.
    # Exact box projection reaches its fixed point on the first of 60 passes.
    for projection in range(settings.projection_steps):
        x=np.clip(x,lower,upper)
    if progress:progress(which,steps+settings.projection_steps,steps+settings.projection_steps)
    attempts=[];selected=input_x
    for damping in settings.acceptance_damping:
        candidate=np.clip(input_x+damping*(x-input_x),lower,upper)
        check=acceptance(robot,obj,source,input_x,candidate,which,settings,initial)
        check['damping']=damping;attempts.append(check)
        if check['accepted']:
            selected=candidate;break
    report={'pass':which,'adam_steps':steps,'projection_steps':settings.projection_steps,
            'runtime_s':time.monotonic()-started,'accepted':any(a['accepted'] for a in attempts),
            'acceptance_attempts':attempts,'jump_frames':int(jumps.sum()),'near_contact_point_frames':int(keep.sum()),
            'objective_trace':trace,'object_and_root_fixed':True}
    return selected,report


def optimize(robot,obj,source,labels,settings,progress=None):
    coarse,switches,coarse_report=stage1(robot,obj,source,labels,settings,progress)
    repaired,repair_report=stage2_pass(robot,obj,source,coarse,'repair',settings,progress)
    smoothed,smoothing_report=stage2_pass(robot,obj,source,repaired,'smoothing',settings,progress)
    return smoothed,switches,{'settings':asdict(settings),'stage1':coarse_report,'repair':repair_report,'smoothing':smoothing_report}
