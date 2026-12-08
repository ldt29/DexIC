from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import shutil

import igl
import mujoco
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
import trimesh

from .common import ART, DATA, LOCAL, ROBOT, LIMITS, SIDES, sha256


def quat_matrix(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


def area_sample(v, f, count, rng):
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    good = area > 1e-15
    tri, area = tri[good], area[good]
    if not len(tri):
        return v[np.arange(count) % len(v)]
    tri = tri[rng.choice(len(tri), count, p=area/area.sum())]
    u, v2 = np.sqrt(rng.random(count)), rng.random(count)
    return (1-u[:, None])*tri[:, 0] + (u*(1-v2))[:, None]*tri[:, 1] + (u*v2)[:, None]*tri[:, 2]


class ObjectGeometry:
    """Exact cached mesh queries; a verified 4 mm grid for iterative cleanup."""
    def __init__(self, path, scale=1.):
        self.path, self.scale = Path(path).resolve(), float(scale)
        mesh = trimesh.load(self.path, force="mesh", process=False)
        self.vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)*scale
        self.faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
        self.watertight = bool(mesh.is_watertight)
        self.bounds_lower=self.vertices.min(axis=0)
        self.bounds_upper=self.vertices.max(axis=0)
        self.aabb = igl.AABB()
        self.aabb.init(self.vertices, self.faces)
        self.winding = igl.FastWindingNumberBVH()
        self.winding.init(self.vertices, self.faces, 2)
        self.surface = area_sample(self.vertices, self.faces, 32, np.random.default_rng(19101))
        self.grid = None
        self.digest = sha256(self.path)
        mesh_key = hashlib.sha256(str(self.path).encode()).hexdigest()[:16]
        candidates = [DATA / "pilot/input/sdf" / f"{mesh_key}_4mm.npz",
                      ART.parents[0] / "hand-opt-v149/cache/sdf" / f"{mesh_key}_4mm.npz"]
        # v149 keys use the absolute path; validate content, never trust the name.
        if abs(scale-1.) < 1e-12:
            for p in candidates:
                if not p.is_file():
                    continue
                with np.load(p, allow_pickle=False) as z:
                    if str(z["mesh_sha256"].item()) != self.digest:
                        continue
                    self.origin = np.asarray(z["origin_m"], float)
                    self.spacing = float(z["spacing_m"])
                    dest = LOCAL / "sdf" / (mesh_key + ".npy")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.with_suffix(".lock").open("a+") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        if not dest.exists():
                            tmp = dest.with_name(dest.name+f".{os.getpid()}.tmp.npy")
                            np.save(tmp, z["signed_distance_m"])
                            os.replace(tmp, dest)
                    self.grid = np.load(dest, mmap_mode="r")
                    break

    def exact(self, points, closest=False):
        shape = np.asarray(points).shape[:-1]
        q = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        sq, ids, cp = self.aabb.squared_distance(self.vertices, self.faces, q)
        distance = np.sqrt(np.maximum(np.asarray(sq), 0.))
        delta = q-cp
        direction = delta / np.maximum(distance[:, None], 1e-10)
        wn = self.winding.winding_number(q)
        inside = np.abs(wn) >= .5
        sd = np.where(inside, -distance, distance)
        grad = direction*np.where(inside, -1., 1.)[:, None]
        uncertain = (not self.watertight) & (np.abs(np.abs(wn)-.5)<.12) & (distance>.005)
        result = (sd.reshape(shape), grad.reshape(shape+(3,)), np.asarray(uncertain).reshape(shape))
        if closest:
            return (*result, np.asarray(cp).reshape(shape+(3,)), direction.reshape(shape+(3,)))
        return result

    def sample(self, points):
        if self.grid is None:
            return self.exact(points)
        shape = np.asarray(points).shape[:-1]
        q = np.asarray(points).reshape(-1, 3)
        c = (q-self.origin)/self.spacing
        # Trilinear values and exact derivatives of the same interpolant.
        dims = np.asarray(self.grid.shape)
        valid = np.all((c>=0)&(c<=dims-1), axis=1)
        c0 = np.minimum(np.maximum(np.floor(c).astype(int), 0), dims-2)
        frac = np.clip(c-c0, 0., 1.)
        sd, grad = np.zeros(len(q)), np.zeros_like(q)
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    b = np.array([ix, iy, iz])
                    w = np.where(b, frac, 1-frac)
                    value = self.grid[c0[:, 0]+ix, c0[:, 1]+iy, c0[:, 2]+iz]
                    sd += value*w.prod(axis=1)
                    grad[:, 0] += value*(2*ix-1)*w[:, 1]*w[:, 2]/self.spacing
                    grad[:, 1] += value*(2*iy-1)*w[:, 0]*w[:, 2]/self.spacing
                    grad[:, 2] += value*(2*iz-1)*w[:, 0]*w[:, 1]/self.spacing
        uncertain = np.zeros(len(q), bool)
        if not valid.all():
            sd[~valid], grad[~valid], uncertain[~valid] = self.exact(q[~valid])
        # The 2 mm cleanup margin is smaller than the cache spacing. Resolve
        # the 12 mm contact band on the original triangles, including gradients.
        near=valid&(np.abs(sd)<=.012)
        if np.any(near):
            sd[near],grad[near],uncertain[near]=self.exact(q[near])
        return sd.reshape(shape), grad.reshape(shape+(3,)), uncertain.reshape(shape)

    def cleanup_sample(self,points,keep_mask):
        """Skip distance/gradient work only where both cleanup losses are zero.

        For an out-of-grid point farther than 2 cm from the object's AABB,
        the exact unsigned mesh distance is at least that AABB distance. We
        still evaluate the SAME winding classifier, including on open meshes.
        If it says outside and the point is not in the input contact-keeping
        mask, collision and keeping losses and their gradients are exactly zero.
        No continuous-distance metric or acceptance check uses these sentinels.
        """
        shape=np.asarray(points).shape[:-1]
        q=np.asarray(points).reshape(-1,3)
        keep=np.asarray(keep_mask,bool).reshape(-1)
        bound=np.linalg.norm(np.maximum(np.maximum(self.bounds_lower-q,q-self.bounds_upper),0.),axis=1)
        candidates=(bound>.020000001)&~keep
        if self.grid is not None:
            coord=(q-self.origin)/self.spacing
            candidates&=~np.all((coord>=0)&(coord<=np.asarray(self.grid.shape)-1),axis=1)
        ids=np.flatnonzero(candidates)
        skip=np.zeros(len(q),bool);uncertain=np.zeros(len(q),bool)
        if len(ids):
            winding=self.winding.winding_number(np.ascontiguousarray(q[ids]))
            outside=np.abs(winding)<.5
            skipped=ids[outside];skip[skipped]=True
            uncertain[skipped]=(not self.watertight)&(np.abs(np.abs(winding[outside])-.5)<.12)
        if not skip.any():return self.sample(points)
        signed=bound.copy();normal=np.zeros_like(q)
        required=~skip
        if required.any():signed[required],normal[required],uncertain[required]=self.sample(q[required])
        return signed.reshape(shape),normal.reshape(shape+(3,)),uncertain.reshape(shape)


@dataclass
class Points:
    bodies: np.ndarray
    local: np.ndarray
    side: np.ndarray
    digit: np.ndarray
    segment: np.ndarray
    category: np.ndarray


class RobotKinematics:
    """MuJoCo FK with analytic adjoints, including MJCF affine mimic joints."""
    def __init__(self, source, samples=8, palm_samples=32):
        import xml.etree.ElementTree as ET
        tree=ET.fromstring(ROBOT.read_text())
        compiler=tree.find('compiler')
        if compiler is None:compiler=ET.SubElement(tree,'compiler')
        compiler.set('usethread','false')
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.body_names = source["h2_dof_names"].astype(str).tolist()
        self.finger_names = {s: source[f"dex5_{s}_finger_joint_names"].astype(str).tolist() for s in SIDES}
        self.names = self.body_names + sum([self.finger_names[s] for s in SIDES], [])
        self.couplings = {}
        for i in range(m.neq):
            if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
                p, a = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
                pn, an = m.joint(p).name, m.joint(a).name
                if pn.startswith("dex5_"):
                    if np.any(m.eq_data[i, 2:5]):
                        raise ValueError("non-affine finger equality")
                    self.couplings[pn] = (an, float(m.eq_data[i, 1]), float(m.eq_data[i, 0]))
        self.variable_names = [n for n in self.names if n not in self.couplings and
                               (n.startswith("dex5_") or any(w in n for w in ("waist", "shoulder", "elbow", "wrist")))]
        self.dim = len(self.variable_names)
        self.jids = np.array([m.joint(n).id for n in self.variable_names])
        self.qadrs = m.jnt_qposadr[self.jids]
        self.hinges = self.jids.tolist()
        self.hinge_vars = list(range(self.dim))
        self.hinge_weights = [1.]*self.dim
        for pn, (an, ratio, beta) in self.couplings.items():
            self.hinges.append(m.joint(pn).id)
            self.hinge_vars.append(self.variable_names.index(an))
            self.hinge_weights.append(ratio)
        self.hinges = np.asarray(self.hinges)
        self.hinge_vars = np.asarray(self.hinge_vars)
        self.hinge_weights = np.asarray(self.hinge_weights)
        self.hinge_bodies = m.jnt_bodyid[self.hinges]
        import csv
        with LIMITS.open() as f:
            self.limits = {r["joint_name"]: tuple(float(r[k]) for k in ("lower_rad", "upper_rad", "velocity_rad_s"))
                           for r in csv.DictReader(f) if r['lower_rad'] and r['upper_rad'] and r['velocity_rad_s']}
        self.lower = np.array([max(self.limits[n][0],m.jnt_range[m.joint(n).id,0]) for n in self.variable_names])
        self.upper = np.array([min(self.limits[n][1],m.jnt_range[m.joint(n).id,1]) for n in self.variable_names])
        self.velocity = np.array([self.limits[n][2] for n in self.variable_names])
        for pn, (an, ratio, beta) in self.couplings.items():
            i = self.variable_names.index(an)
            pl, pu, pv = self.limits[pn]
            values = sorted(((pl-beta)/ratio, (pu-beta)/ratio))
            self.lower[i], self.upper[i] = max(self.lower[i], values[0]), min(self.upper[i], values[1])
            self.velocity[i] = min(self.velocity[i], pv/abs(ratio))
        self.hand_variables = np.array([n.startswith("dex5_") for n in self.variable_names])
        self.arm_variables = np.array([not n.startswith("dex5_") and "waist" not in n for n in self.variable_names])
        self.waist_variables = np.array(["waist" in n for n in self.variable_names])
        self.points, self.landmarks, self.tips, self.base_axes, self.self_pairs, self.self_radii = self._build_points(samples, palm_samples)
        self.ancestor = np.zeros((len(self.points.bodies), len(self.hinges)), bool)
        for i, b in enumerate(self.points.bodies):
            ancestors = set()
            while b:
                ancestors.add(int(b)); b = int(m.body_parentid[b])
            self.ancestor[i] = np.isin(self.hinge_bodies, list(ancestors))
        self.ordered_bodies = np.unique(self.points.bodies)
        self.body_point_ids = [np.flatnonzero(self.points.bodies==b) for b in self.ordered_bodies]

    def _mesh(self, gid):
        m = self.model
        mid = int(m.geom_dataid[gid])
        va, vn, fa, fn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid]), int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        v = m.mesh_vert[va:va+vn].astype(float)
        f = m.mesh_face[fa:fa+fn].astype(int)
        return v @ quat_matrix(m.geom_quat[gid]).T + m.geom_pos[gid], f

    def _build_points(self, samples, palm_samples):
        import re
        m = self.model
        bodies, local, sides, digits, segments, cats = [], [], [], [], [], []
        def add(b, p, side=-1, digit=-1, seg=-1, cat=0):
            ids = np.arange(len(bodies), len(bodies)+len(np.atleast_2d(p)))
            for x in np.atleast_2d(p):
                bodies.append(b); local.append(x); sides.append(side); digits.append(digit); segments.append(seg); cats.append(cat)
            return ids
        lm_names = ["pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "left_knee_link", "right_knee_link",
                    "left_ankle_pitch_link", "right_ankle_pitch_link", "torso_link", "head_yaw_link",
                    "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link",
                    "left_wrist_yaw_link", "right_wrist_yaw_link", "dex5_left_base_link00L", "dex5_right_base_link00"]
        landmarks = np.array([add(m.body(n).id, [0,0,0], cat=1)[0] for n in lm_names])
        rng = np.random.default_rng(19117)
        tips = np.empty((2, 5), int)
        capsules = [[], []]
        capsule_radii = {}
        for gid in range(m.ngeom):
            if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
                continue
            b = int(m.geom_bodyid[gid]); name = m.body(b).name
            if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            v, f = self._mesh(gid)
            side = 0 if name.startswith("dex5_left") else 1 if name.startswith("dex5_right") else -1
            if side >= 0:
                match = re.search(r"Link_(\d)(\d)[LR]$", name)
                digit, seg = (int(match[1])-1, int(match[2])) if match else (-1,0)
                count = samples if match else palm_samples
                add(b, area_sample(v,f,count,rng), side,digit,seg,2)
                center = (v.min(0)+v.max(0))*.5
                # A per-link capsule approximation; fixed input overlaps are exempt.
                ext = np.ptp(v,axis=0); axis = int(np.argmax(ext)); radius = float(np.sort(ext)[-2]*.48)
                length = max(float(ext[axis])*.5-radius,0.)
                endpoints = np.tile(center,(2,1)); endpoints[0,axis]-=length;endpoints[1,axis]+=length
                ci=add(b,endpoints,side,digit,seg,3);capsules[side].append((ci,b,digit,seg));capsule_radii[int(ci[0])] = radius
                if seg==4:
                    # Furthest mesh point along the phalanx's principal extent.
                    tip = center.copy(); tip[axis]=v[:,axis].max()
                    tips[side,digit]=add(b,tip,side,digit,seg,4)[0]
            else:
                # Include extrema for floor coverage and area samples for object collisions.
                extremal = np.unique(np.r_[np.argmin(v,axis=0),np.argmax(v,axis=0)])
                add(b,np.vstack((v[extremal],area_sample(v,f,4,rng))),cat=2)
        base_axes=[]
        for s in range(2):
            b=m.body("dex5_left_base_link00L" if s==0 else "dex5_right_base_link00").id
            base_axes.append(add(b,np.vstack((np.zeros(3),np.eye(3)*.02)),s,cat=5))
        pairs=[];radii=[]
        for capsule in capsules:
            for i,(a,ab,ad,aseg) in enumerate(capsule):
                for b,bb,bd,bseg in capsule[i+1:]:
                    if ab==m.body_parentid[bb] or bb==m.body_parentid[ab]:continue
                    if ad==bd and abs(aseg-bseg)<=1:continue
                    pairs.append([*a,*b]);radii.append(capsule_radii[int(a[0])]+capsule_radii[int(b[0])])
        return Points(np.asarray(bodies),np.asarray(local),np.asarray(sides),np.asarray(digits),np.asarray(segments),np.asarray(cats)),landmarks,tips,np.asarray(base_axes),np.asarray(pairs),np.asarray(radii)

    def source_variables(self, source, hz=30, optimized=False):
        body = source[f"h2_dof_pos_optimized_{hz}hz"] if optimized and f"h2_dof_pos_optimized_{hz}hz" in source else source[f"h2_dof_pos_{hz}hz"]
        names=source.get("h2_dof_optimized_joint_names",source["h2_dof_names"]).astype(str).tolist() if optimized else source["h2_dof_names"].astype(str).tolist()
        mapping={n: body[:,i] for i,n in enumerate(names)}
        for s in SIDES:
            for i,n in enumerate(source[f"dex5_{s}_finger_joint_names"].astype(str)):
                mapping[n]=source[f"dex5_{s}_finger_angles_{hz}hz"][:,i]
        return np.stack([mapping[n] for n in self.variable_names],axis=1).astype(float)

    def full_qpos(self, x, source, hz=30, optimized=False):
        t=len(x);m=self.model
        q=np.tile(m.qpos0,(t,1))
        q[:,:3]=source.get(f"h2_root_pos_optimized_{hz}hz",source[f"h2_root_pos_{hz}hz"]) if optimized else source[f"h2_root_pos_{hz}hz"]
        q[:,3:7]=source[f"h2_root_quat_wxyz_{hz}hz"]
        body=source.get(f"h2_dof_pos_optimized_{hz}hz",source[f"h2_dof_pos_{hz}hz"]) if optimized else source[f"h2_dof_pos_{hz}hz"]
        bnames=source.get("h2_dof_optimized_joint_names",source["h2_dof_names"]) if optimized else source["h2_dof_names"]
        for i,n in enumerate(bnames.astype(str)):q[:,m.jnt_qposadr[m.joint(n).id]]=body[:,i]
        q[:,self.qadrs]=x
        for pn,(an,alpha,beta) in self.couplings.items():
            q[:,m.jnt_qposadr[m.joint(pn).id]]=alpha*x[:,self.variable_names.index(an)]+beta
        return q

    def fk(self, x, source, hz=30, optimized=False):
        q=self.full_qpos(x,source,hz,optimized)
        t=len(q);m=self.model;d=self.data
        p=np.empty((t,len(self.points.bodies),3));axis=np.empty((t,len(self.hinges),3));anchor=np.empty_like(axis)
        for i in range(t):
            d.qpos[:]=q[i];mujoco.mj_kinematics(m,d)
            rot=d.xmat[self.points.bodies].reshape(-1,3,3)
            p[i]=d.xpos[self.points.bodies]+np.einsum('nij,nj->ni',rot,self.points.local)
            axis[i]=d.xaxis[self.hinges];anchor[i]=d.xanchor[self.hinges]
        return p,axis,anchor

    def jacobian(self, p, axis, anchor):
        j=np.cross(axis[None,:,:],p[:,None,:]-anchor[None,:,:])*self.ancestor[:,:,None]
        out=np.zeros((len(p),3,self.dim))
        for h,v in enumerate(self.hinge_vars):out[:,:,v]+=j[:,h,:]*self.hinge_weights[h]
        return out

    def vjp(self,p,axis,anchor,gradient):
        t=len(p);m=self.model
        force=np.zeros((t,m.nbody,3));moment=np.zeros_like(force)
        for b,ids in zip(self.ordered_bodies,self.body_point_ids):
            force[:,b]=gradient[:,ids].sum(axis=1)
            moment[:,b]=np.cross(p[:,ids],gradient[:,ids]).sum(axis=1)
        for b in range(m.nbody-1,0,-1):
            parent=int(m.body_parentid[b]);force[:,parent]+=force[:,b];moment[:,parent]+=moment[:,b]
        hgrad=np.sum(axis*(moment[:,self.hinge_bodies]-np.cross(anchor,force[:,self.hinge_bodies])),axis=-1)
        result=np.zeros((t,self.dim))
        for h,v in enumerate(self.hinge_vars):result[:,v]+=hgrad[:,h]*self.hinge_weights[h]
        return result

    def decode(self,x,source,hz=30):
        body=np.asarray(source[f"h2_dof_pos_{hz}hz"],float).copy()
        for j,n in enumerate(self.body_names):
            if n in self.variable_names:body[:,j]=x[:,self.variable_names.index(n)]
        fingers={}
        for s in SIDES:
            vals=[]
            for n in self.finger_names[s]:
                if n in self.couplings:
                    an,a,b=self.couplings[n];vals.append(a*x[:,self.variable_names.index(an)]+b)
                else:vals.append(x[:,self.variable_names.index(n)])
            fingers[s]=np.stack(vals,axis=1)
        return body,fingers


def object_frame(p,source,hz=30):
    rotation=quat_matrix(source[f"object_quat_wxyz_{hz}hz"])
    return np.einsum('tnj,tjk->tnk',p-source[f"object_pos_{hz}hz"][:,None,:],rotation),rotation


def capsule_distances(p, pairs, radii):
    a,b,c,d=[p[:,pairs[:,i]] for i in range(4)]
    u,v,w=b-a,d-c,a-c
    aa=np.sum(u*u,axis=-1);bb=np.sum(u*v,axis=-1);cc=np.sum(v*v,axis=-1)
    dd=np.sum(u*w,axis=-1);ee=np.sum(v*w,axis=-1)
    den=aa*cc-bb*bb
    s=np.clip((bb*ee-cc*dd)/np.maximum(den,1e-12),0,1)
    t=np.clip((bb*s+ee)/np.maximum(cc,1e-12),0,1)
    s=np.clip((bb*t-dd)/np.maximum(aa,1e-12),0,1)
    delta=a+s[...,None]*u-c-t[...,None]*v
    norm=np.linalg.norm(delta,axis=-1)
    return norm-radii[None,:],delta/np.maximum(norm[...,None],1e-9),s,t
