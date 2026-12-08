"""Fewest-hop annulus planner in box-centre coordinates. Each release starts a new solve."""
from dataclasses import dataclass
import math
import numpy as np
from dexic.composition.geometry import wrap, center, yaw, rotate

def intersections(s,t,r1,r2):
    delta=t-s;d=np.linalg.norm(delta)
    if d<1e-9:
        if abs(r1-r2)>1e-8:return []
        return [s+r1*np.array([math.cos(a),math.sin(a)]) for a in np.linspace(0,2*np.pi,12,endpoint=False)]
    if d>r1+r2+1e-9 or d<abs(r1-r2)-1e-9:return []
    v=delta/d;a=(r1*r1-r2*r2+d*d)/(2*d);h=math.sqrt(max(0.,r1*r1-a*a))
    foot=s+a*v;cross=np.array([-v[1],v[0]])*h
    return [foot+cross,foot-cross] if h>1e-8 else [foot]

@dataclass
class Edge:
    name:str
    data:dict
    def __post_init__(self):
        for key in ('r','beta','gamma','entry','root'):setattr(self,key,self.data[key])
        self.low,self.high=self.data['q10_q90']
        angles=sorted((int(k),v['p']) for k,v in self.data['bins'].items())
        self.degrees=np.array([angles[-1][0]-360,*[i for i,_ in angles],angles[0][0]+360])
        self.probs=np.array([angles[-1][1],*[p for _,p in angles],angles[0][1]])
    def prob(self,twist):
        return float(np.interp(math.degrees(wrap(twist)),self.degrees,self.probs))

@dataclass
class Node:
    xy:np.ndarray
    angle:float
    base:np.ndarray
    route:tuple=()
    prob:float=1.
    travel:float=0.
    spread:float=0.

def heading(v):return math.atan2(v[1],v[0])
def unit(a):return np.array([math.cos(a),math.sin(a)])

def move(n,e,theta):
    chart=wrap(theta-e.beta);twist=wrap(chart-n.angle)
    entry=n.xy+rotate(e.entry[:2],chart);base=n.xy+rotate(e.root[:2],chart)
    dist=np.linalg.norm(n.base[:2]-entry);turn=abs(wrap(e.entry[2]+chart-n.base[2]))
    walk=dist+.2*turn;p=e.prob(twist) if dist/.32+turn/.7<=40 else 0.
    xy=n.xy+e.r*unit(theta);a=wrap(chart+e.gamma)
    row=(e.name,float(twist),xy.tolist(),float(a),p)
    return Node(xy,a,np.r_[base,wrap(chart+e.root[2])],n.route+(row,),n.prob*p,n.travel+walk,n.spread+(e.high-e.low)**2)

def plan(model,op,rp,goal,offset,limit):
    edges=[Edge(k,v) for k,v in model.items()]
    start=center(op,offset)[:2];src=Node(start,yaw(op),np.r_[rp[:2],yaw(rp)])
    target=np.array(goal[:2]);gy=goal[2];front=[src];best=None
    def consider(out,witness=None,robust=0.):
        nonlocal best
        err=float(np.linalg.norm(out.xy-target));ang=abs(wrap(out.angle-gy))
        hit=err<=.25 and ang<=np.pi/12
        loss=max(0.,err-.25)+.42*max(0.,ang-np.pi/12)
        if hit and out.prob>0:key=(0,len(out.route),-out.prob,-robust,out.spread,out.travel,err)
        elif out.prob>0:key=(1,loss,-out.prob,len(out.route),out.spread,-robust,out.travel)
        else:key=(2,loss,len(out.route),out.spread,-robust,out.travel,err)
        if best is None or key<best[0]:best=(key,out,witness,robust,err,ang,hit)
    # Straight one-hop direction and the heading imposed by the terminal attitude.
    for e in edges:
        for a in (heading(target-start),gy-e.gamma+e.beta):
            consider(move(src,e,a))
    max_r=max(e.r for e in edges)
    for depth in range(2,limit+1):
        if best[0][0]==0 and len(best[1].route)<depth:break
        future={}
        for n in front:
            gap=target-n.xy;d=float(np.linalg.norm(gap));at=heading(gap)
            for first in edges:
                for last in edges:
                    if abs(first.r-last.r)-.25>d or d>first.r+last.r+.25:continue
                    # The yaw-constrained witness finds solutions inside the target disk
                    # as well as exact intersections at the registered target centre.
                    final_angle=gy-last.gamma+last.beta
                    w_yaw=target-last.r*unit(final_angle)
                    trials=[(w,target,False) for w in intersections(n.xy,target,first.r,last.r)]
                    if np.linalg.norm(w_yaw-n.xy)>1.e-8:
                        w=n.xy+first.r*unit(heading(w_yaw-n.xy))
                        t=w+last.r*unit(final_angle);trials.append((w,t,True))
                    for w,t,adjusted in trials:
                        first_dir=heading(w-n.xy);last_dir=heading(t-w)
                        mid=move(n,first,first_dir);end=move(mid,last,last_dir)
                        # Separation margin to either internal/external tangency,
                        # after accounting for both independently measured annulus widths.
                        sep=float(np.linalg.norm(t-n.xy))
                        margin=min(first.low+last.low-sep,sep-max(first.high-last.low,last.high-first.low,0.))
                        transverse=abs(math.sin(last_dir-first_dir))
                        # Radius of a local disk about W contained in both empirical bands.
                        clearance=max(0.,min(first.r-first.low,first.high-first.r,last.r-last.low,last.high-last.r))
                        robustness=min(clearance,margin*.5)*transverse if margin>=0 else margin
                        witness=dict(S=n.xy.tolist(),T=target.tolist(),circle_T=t.tolist(),W=w.tolist(),prefix=len(n.route),
                            clips=[first.name,last.name],radii=[first.r,last.r],annuli=[[first.low,first.high],[last.low,last.high]],
                            intersections=[v.tolist() for v in intersections(n.xy,t,first.r,last.r)],disk_adjusted=adjusted,margin_m=margin,cross_sine=transverse,local_clearance_m=clearance)
                        consider(end,witness,robustness)
                if depth==limit:continue
                # Aim whole prefix hops along ST. If pickup sectors prohibit that
                # heading, also retain native and nearby measured steering sectors.
                dirs=[at,n.angle+first.beta]
                for deg,q in first.data['bins'].items():
                    if q['p']>0 and int(deg)!=0:dirs.append(n.angle+first.beta+np.deg2rad(int(deg)))
                for angle in dirs:
                    v=move(n,first,angle)
                    if v.prob<=0:continue
                    consider(v)
                    rem=np.linalg.norm(target-v.xy)
                    if rem>(limit-len(v.route))*max_r+.25:continue
                    cell=(round(v.xy[0]/.18),round(v.xy[1]/.18),round(v.angle/.20))
                    rank=rem-.35*math.log(max(v.prob,1.e-15))+.012*v.travel
                    if cell not in future or rank<future[cell][0]:future[cell]=(rank,v)
        if best[0][0]==0:break
        front=[v for _,v in sorted(future.values(),key=lambda p:p[0])[:14]]
        if not front:break
    _,node,witness,robust,err,ang,hit=best
    # Report both geometric and empirically supported predictions. Only physics scores a hit.
    shift=rotate(start-op[:2],-yaw(op));pred=[]
    for name,twist,pos,a,p in node.route:
        origin=np.array(pos)-rotate(shift,a);pred.append([*origin,a])
    return dict(actions=[q[0] for q in node.route],steering_rad=[q[1] for q in node.route],
        predicted_centres=[q[2] for q in node.route],predicted_object_xy_yaw=pred,within_goal=bool(hit and node.prob>0),
        geometric_hit=bool(hit),estimated_joint_probability=float(node.prob),walk_cost=float(node.travel),
        predicted_center_error=err,predicted_yaw_error=float(ang),overlap_score=float(robust),intersection=witness)
