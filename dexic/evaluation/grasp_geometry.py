"""CPU contact geometry and uniform grasp metrics, with explicit evidence provenance."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from pathlib import Path
import collections, re
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

FINGERS=['thumb','index','middle','ring','pinky']
SOURCES=['fingers','palm','wrist','forearm','upperarm','torso','legs','ground','other_objects','unknown']
G1_CLASSES=['floorlamp','largebox','smallbox','tripod','woodchair','clothesstand','largetable','smalltable','whitechair']

def classify(path):
    """Use the deepest original geometry-path segment; never count two phalanges as two fingers."""
    if '/Object' in path: return ('other_objects',None,None,None)
    if '/Robot/' not in path and 'Robot_Geometry' not in path:
        return ('ground',None,None,None) if any(s in path.lower()for s in ['ground','plane','floor']) else ('unknown',None,None,None)
    seg=path.split('/')
    hand=[]
    for x in seg:
        g=re.fullmatch(r'([LR])_(thumb|index|middle|ring|pinky)_(proximal_base|proximal|intermediate|distal|tip)',x)
        if g:hand.append(('fingers',g[1],g[2],x))
        g=re.fullmatch(r'dex5_(left|right)_Link_([1-5])([1-4])([LR])',x)
        if g:hand.append(('fingers','L'if g[1]=='left'else'R',FINGERS[int(g[2])-1],x))
        if x in ['L_hand_base_link','R_hand_base_link','dex5_left_base_link00L','dex5_right_base_link00']:
            hand.append(('palm','L'if x.startswith('L_')or'left'in x else'R',None,x))
    if hand:return hand[-1]
    # Explicit links deeper in a limb determine the force source.
    low=path.lower()
    if 'wrist_'in low:return ('wrist',None,None,None)
    if 'elbow_'in low:return ('forearm',None,None,None)
    if 'shoulder_'in low:return ('upperarm',None,None,None)
    if any(x in low for x in ['hip_','knee_','ankle_']):return ('legs',None,None,None)
    return ('torso',None,None,None)

def obj_key(path):
    g=re.search(r'/Object(\d*?)(?:/|$)',path)
    return g[1] if g else None

class Geometry:
    def __init__(self, model):
        self.m=mujoco.MjModel.from_binary_path(str(model)); self.d=mujoco.MjData(self.m)
        self.names=[self.m.geom(g).name or ''for g in range(self.m.ngeom)]
        self.tags=[classify(n)for n in self.names]
        self.object_keys=[obj_key(n)for n in self.names]
        # Native composition scenes also name free objects BoxB/StandC/etc.
        # Identify those by their non-robot free-joint ancestor, not a path substring.
        for g in range(self.m.ngeom):
            if self.object_keys[g] is not None:continue
            b=int(self.m.geom_bodyid[g])
            while b:
                js=range(int(self.m.body_jntadr[b]),int(self.m.body_jntadr[b]+self.m.body_jntnum[b]))
                if any(self.m.jnt_type[j]==0 for j in js):
                    if 'Robot'not in(self.m.body(b).name or''):
                        self.object_keys[g]='body:'+str(b)
                        self.tags[g]=('other_objects',None,None,None)
                    break
                b=int(self.m.body_parentid[b])
        self.name_ids={n:i for i,n in enumerate(self.names)}
        self.root_joint=next(j for j in range(self.m.njnt)if self.m.jnt_type[j]==0 and'Robot'in(self.m.joint(j).name or''))
        self.rootadr=int(self.m.jnt_qposadr[self.root_joint])
        self.joint_suffix={}
        for j in range(self.m.njnt):
            n=self.m.joint(j).name or ''
            self.joint_suffix[n]=j
        self.phalanges=sorted(set(t[3]for t in self.tags if t[3]))
        self.finger_joints=[]
        for j in range(self.m.njnt):
            n=self.m.joint(j).name or ''
            # Flexion only: exclude spread/yaw; H2 thumb Roll_12 is flexion.
            g=re.search(r'([LR])_(thumb|index|middle|ring|pinky)_(proximal_pitch|proximal|intermediate|distal)_joint$',n)
            h=re.search(r'dex5_(left|right)_(Pitch_\d\d[LR]|Roll_12[LR])$',n)
            if not(g or h):continue
            side=g[1]if g else('L'if h[1]=='left'else'R');adr=int(self.m.jnt_qposadr[j]);lo,hi=self.m.jnt_range[j];neutral=float(self.m.qpos0[adr]);close=float(hi if abs(hi-neutral)>=abs(lo-neutral)else lo)
            self.finger_joints.append((j,side,adr,neutral,1. if close>=neutral else -1.,max(abs(close-neutral),1e-9)))
        self.object_geoms={k:[i for i,x in enumerate(self.object_keys)if x==k]for k in set(self.object_keys)if k is not None}
        self.verts_cache={}

    def joint(self,name):
        found=[j for n,j in self.joint_suffix.items()if n==name or n.endswith('_'+name)or n.endswith('/'+name)]
        if len(found)!=1:raise ValueError(('joint suffix',name,len(found)))
        return found[0]

    def object_joint(self,key):
        gs=self.object_geoms[key];bid=int(self.m.geom_bodyid[gs[0]])
        while bid:
            js=[j for j in range(int(self.m.body_jntadr[bid]),int(self.m.body_jntadr[bid]+self.m.body_jntnum[bid]))if self.m.jnt_type[j]==0]
            if js:return js[0]
            bid=int(self.m.body_parentid[bid])
        raise ValueError(('missing object free joint',key))

    def object_verts(self,key):
        if key in self.verts_cache:return self.verts_cache[key]
        m,d=self.m,self.d;mujoco.mj_kinematics(m,d)
        j=self.object_joint(key);b=int(m.jnt_bodyid[j]);rot=d.xmat[b].reshape(3,3);p=d.xpos[b];vs=[]
        for g in self.object_geoms[key]:
            if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
            mid=int(m.geom_dataid[g]);a=int(m.mesh_vertadr[mid]);n=int(m.mesh_vertnum[mid]);v=m.mesh_vert[a:a+n]
            vs.append((v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-p)@rot)
        v=np.concatenate(vs)
        if len(v)>1000:
            try:v=v[ConvexHull(v).vertices]
            except Exception:pass
        self.verts_cache[key]=v
        return v

    def set(self,qpos,qvel=None,ctrl=None,forward=False):
        d=self.d;d.qpos[:]=qpos
        if qvel is not None:d.qvel[:]=qvel
        else:d.qvel[:]=0
        d.qacc_warmstart[:]=0
        if ctrl is not None:d.ctrl[:]=ctrl
        else:d.ctrl[:]=0
        if forward:mujoco.mj_forward(self.m,d)
        else:mujoco.mj_kinematics(self.m,d);mujoco.mj_comPos(self.m,d);mujoco.mj_collision(self.m,d)

    def sample(self,key,measured=None,measured_groups=None,recomputed_forces=False):
        """measured: original world-frame contact tuples (g0,g1,force,valid).
        measured_groups: original summed normal force per hand-body; normals remain CPU reconstruction.
        """
        m,d=self.m,self.d;out=[];pen=0.;geonorm=collections.defaultdict(list)
        for ci in range(d.ncon):
            c=d.contact[ci];g0,g1=map(int,c.geom);k0,k1=self.object_keys[g0],self.object_keys[g1]
            if(k0==key)==(k1==key):continue
            other=g1 if k0==key else g0;tag=self.tags[other];n=np.asarray(c.frame).reshape(3,3)[0]*( -1 if k0==key else 1)
            if tag[0]in ['fingers','palm']:
                pen=max(pen,max(0.,-float(c.dist)))
            geonorm[tuple(sorted((g0,g1)))].append(n)
            if recomputed_forces:
                f=np.zeros(6);mujoco.mj_contactForce(m,d,ci,f);world=np.asarray(c.frame).reshape(3,3).T@f[:3]*(-1 if k0==key else 1)
                out.append((tag,float(max(f[0],0)),n,world))
            elif measured_groups is not None:
                t=tag[3]
                if t and measured_groups.get(t,0)>1:
                    out.append((tag,float(measured_groups[t]),n,None))
        unmatched=0
        if measured is not None:
            out=[]
            for g0,g1,f,valid in measured:
                k0,k1=self.object_keys[g0],self.object_keys[g1]
                if(k0==key)==(k1==key)or not valid:continue
                other=g1 if k0==key else g0;tag=self.tags[other];norms=geonorm.get(tuple(sorted((g0,g1))),[])
                world=np.asarray(f[:3])* (-1 if k0==key else 1)
                n=norms[0]if norms else None
                # world-space force, despite historical key 'force_contact_frame'.
                normal=max(0.,float(world@n))if n is not None else float(np.linalg.norm(world))
                if n is None and np.linalg.norm(world)>1:unmatched+=1
                out.append((tag,normal,n,world))
        hit=collections.defaultdict(float);normals={'L':[],'R':[]};src=np.zeros(len(SOURCES));up=np.zeros(len(SOURCES));force_exact=measured is not None or recomputed_forces
        for tag,f,n,world in out:
            src[SOURCES.index(tag[0])]+=float(np.linalg.norm(world))if world is not None else f
            if world is not None:up[SOURCES.index(tag[0])]+=float(max(world[2],0))
            if tag[3]:hit[tag[3]]+=f
            if tag[1] and f>1 and n is not None:normals[tag[1]].append((tag[2],n))
        # Original per-body channels are authoritative for step counts, not duplicate collision pairs.
        if measured_groups is not None:hit.update(measured_groups)
        fingers={s:set(self._finger_from_phalanx(k)for k,f in hit.items()if f>1 and self._side(k)==s)-{None}for s in ['L','R']}
        multi={s:len(fingers[s])>=2 for s in ['L','R']}
        opp={s:any(f=='thumb'and g not in ['thumb',None]and float(n@v)<0 for f,n in normals[s]for g,v in normals[s])for s in ['L','R']}
        both=any(float(n@v)<0 for _,n in normals['L']for _,v in normals['R'])
        flex={}
        for side in ['L','R']:
            fs=[(d.qpos[a]-q0)*sgn for _,s,a,q0,sgn,ran in self.finger_joints if s==side]
            ns=[(d.qpos[a]-q0)*sgn/ran for _,s,a,q0,sgn,ran in self.finger_joints if s==side]
            flex[side]=[float(np.mean(fs)),float(np.mean(ns))]if fs else [None,None]
        return dict(pen=pen,hit={k:bool(v>1)for k,v in hit.items()},multi=multi,opp=opp,bilateral=both,force_N=src.tolist()if force_exact else None,up_N=up.tolist()if force_exact else None,flex=flex,unmatched=unmatched)

    @staticmethod
    def _side(k):return 'L'if k.startswith('L_')or'left'in k else'R'
    @staticmethod
    def _finger_from_phalanx(k):
        for f in FINGERS:
            if f in k:return f
        g=re.search(r'Link_([1-5])\d',k)
        return FINGERS[int(g[1])-1]if g else None

def summarize(samples, raised, phalanges, complete_substeps=False):
    raised=np.asarray(raised,dtype=bool);n=len(samples);den=int(raised.sum());pen=np.array([s['pen']for s in samples]);contact=np.array([any(s['hit'].values())for s in samples]);grasp=contact|raised
    def fraction(a,mask=raised):return float(np.asarray(a)[mask].mean())if mask.any()else None
    multi={s:fraction([x['multi'][s]for x in samples])for s in ['L','R']};opp={s:fraction([x['opp'][s]for x in samples])for s in ['L','R']};bi=fraction([x['bilateral']for x in samples]);quat=fraction([any(x['opp'].values())or x['bilateral']for x in samples])
    ph={p:int(sum(x['hit'].get(p,False)for x in samples))for p in phalanges}
    sources=None;up=None;hand=None;nonhand=None
    if all(x['force_N']is not None for x in samples) and den:
        f=np.asarray([x['force_N']for x in samples])[raised];u=np.asarray([x['up_N']for x in samples])[raised];fs=f.sum(0);us=u.sum(0)
        sources={k:dict(mean_force_norm_N=float(fs[i]/den),fraction_of_summed_force_norm=float(fs[i]/max(fs.sum(),1e-12)))for i,k in enumerate(SOURCES)}
        up={k:dict(mean_positive_vertical_N=float(us[i]/den),fraction_of_positive_vertical=float(us[i]/max(us.sum(),1e-12)))for i,k in enumerate(SOURCES)}
        hand=float(us[:2].sum()/max(us.sum(),1e-12));nonhand=float(us[2:7].sum()/max(us.sum(),1e-12))
    flex={s:dict(mean_flexion_rad=fraction([x['flex'][s][0]if x['flex'][s][0]is not None else np.nan for x in samples],grasp),mean_fraction_of_neutral_to_closed_range=fraction([x['flex'][s][1]if x['flex'][s][1]is not None else np.nan for x in samples],grasp))for s in ['L','R']}
    for s in flex:
        for k,v in flex[s].items():
            if v is not None and not np.isfinite(v):flex[s][k]=None
    peak=float(pen[grasp].max())if grasp.any()else float(pen.max(initial=0));bad=fraction(pen>.005,grasp);deep=fraction(pen>.02,raised)
    contact_lift=fraction(contact);proof=[]
    if den<10:proof.append('fewer_than_10_mesh_bottom_above_2cm_samples')
    if quat is not None and quat<.8:proof.append('opposed_grasp_fraction_below_0.8')
    if peak>=.005:proof.append('hand_object_penetration_at_least_5mm')
    if not complete_substeps:proof.append('complete_substep_witness_unavailable')
    if hand is None:proof.append('load_source_force_decomposition_unavailable')
    elif hand<.8:proof.append('finger_palm_positive_vertical_fraction_below_0.8')
    if nonhand is not None and nonhand>.1:proof.append('arm_body_positive_vertical_fraction_above_0.1')
    if den and contact_lift is not None and contact_lift<.2:grade='C';reason='effective_hand_contact_below_20pct_of_lifted_samples'
    elif nonhand is not None and nonhand>=.5:grade='C';reason='arm_body_dominates_positive_vertical_support'
    elif deep is not None and deep>=.1:grade='C';reason='hand_object_depth_over_20mm_on_at_least_10pct_of_lifted_samples'
    elif not proof:grade='A';reason='all_uniform_A_requirements_satisfied'
    elif contact.any():grade='B';reason='hand_contact_observed_but_A_requirements_not_satisfied_or_not_certified'
    else:grade='C';reason='no_effective_hand_contact_observed'
    return dict(grade=grade,grade_reason=reason,A_exclusion_reasons=proof,samples=n,raised_samples=den,hand_contact_fraction_lifted=contact_lift,multi_finger_fraction_lifted=multi,thumb_opposition_fraction_lifted=opp,bilateral_opposition_fraction_lifted=bi,any_opposed_grasp_fraction_lifted=quat,per_phalanx_contact_hit_steps=ph,source_load_lifted=sources,positive_vertical_load_lifted=up,finger_palm_positive_vertical_fraction=hand,arm_body_positive_vertical_fraction=nonhand,hand_object_max_penetration_m=peak,penetration_gt5mm_fraction_grasp=bad,penetration_gt5mm_fraction_episode=float((pen>.005).mean()),penetration_gt20mm_fraction_lifted=deep,finger_flexion=flex,unmatched_force_contact_normals=sum(x.get('unmatched',0)for x in samples),complete_substeps=complete_substeps)
