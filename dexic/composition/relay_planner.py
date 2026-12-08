"""Execute measured multi-object CX relays with the CT reset and frozen policies."""
import ast, argparse, copy, math, random
from protocol import *
from dexic.composition.geometry import *
from isaaclab.app import add_launcher_args, launch_simulation
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--mode',choices=['gpt','fixed','grid_fixed','geo'],required=True)
add_launcher_args(parser)
args=parser.parse_args()
import numpy as np, torch, mujoco, warp as wp, mujoco_warp as mjw
from dexic.world_model.g1.kinematics import G1Kinematics
from dexic.world_model.g1.motion import MotionLib, CONTROL_DT
from dexic.world_model.g1.env import TrackingSim, make_sim
from dexic.world_model.g1.mdp import MDP, OBS_DIM, unflatten_state
from dexic.world_model.g1.robot import default_joint_pos_list
from dexic.world_model.g1.networks import Policy
from supermimic.rotations import quat_to_mat,mat_to_quat
import supermimic.networks as networks
from ring_steer import steer_reference
from planning import routes
from geometry_de import choose,permutations
dev=device='cpu'
torch.set_num_threads(1)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
out=args.out; d=out.parent
out.mkdir(parents=True,exist_ok=True)
sc=read(d/'scenario.json'); n=sc['n']
# Import the existing functions without executing CX's one-box CLI or reset.
source=(CX/'ring.py').read_text()
tree=ast.parse(source)
defs=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
exec(compile(ast.Module(body=defs,type_ignores=[]),str(CX/'ring.py'),'exec'))
def all_boxes():
    return np.stack([env.objects[k].data.root_link_pose_w.torch[0].numpy().copy() for k in active_ids])
def record(phase):
    op,rp,j=poses()
    trace.append((phase,hop,op,rp,j))
    all_trace.append(all_boxes())
    roles.append(active)
    if phase=='initial':return
    contacts=solver.mjw_data.contact
    count=int(wp.to_torch(solver.mjw_data.nacon)[0])
    pairs=wp.to_torch(contacts.geom)[:count].numpy()
    for i,k in enumerate(active_ids):
        if phase=='track' and i==active:continue
        a,b=pairs[:,0],pairs[:,1]
        violations[i]+=int(np.count_nonzero((prop_masks[i][a]&~ground[b])|(prop_masks[i][b]&~ground[a])))
def snapshot():
    return dict(seed=args.seed,layout=sc['layout'],root=poses()[1].tolist(),objects=all_boxes().tolist(),target_centres=sc['centres'],target_yaws=[yaw(g) for g in sc['goals']])
kin=G1Kinematics(dev);library={}
main=motion=load(CLIP);ver=vertices(mesh('largebox'));offset=OFFSET
ck=torch.load(CK,map_location=dev,weights_only=False)
K,H=ck['args']['goal_frames'],ck['args']['hist']
networks.AMP_DTYPE=torch.bfloat16 if ck['args'].get('amp')=='bf16' else None
actor=Policy(OBS_DIM,112*K,hist=H).eval();actor.load_state_dict(ck['pi'])
amp=A/'g1-amp-controller-20261108';ctrl=AmpAdapter(amp/'amp_slope_walk_stand.onnx',amp/'depth_imgs_clean.npy')
cfg=make_sim(dev,args);cfg.physics.solver_cfg.nconmax=512;cfg.physics.solver_cfg.njmax=2000
mdp=MDP(kin,motion,torch.tensor(default_joint_pos_list()))
is_gather=sc['layout'].startswith('gather')
goals=np.array(sc['goals']) if not is_gather else None
anchor=None
# The reset is taken from the same CT specialization as the no-relay control.
cmd=ct_driver(d,sc)
a=argparse.Namespace(distance=.8,lateral=0,yaw_offset=.2+sc['root_noise'][2]+sc.get('root_clearance_yaw',0),b_motion_dir=str(BOX),c_motion_dir=str(BOX))
ct=(d/'episode.py').read_text()
reset=ct.split('with launch_simulation(cfg,a),torch.no_grad():\n',1)[1].split(' # Audit B',1)[0]
import textwrap
result={}
with launch_simulation(cfg,args),torch.no_grad():
    exec(compile(textwrap.dedent(reset),'<paired CT initialization>','exec'))
    from geometry import yaw
    active_ids=[1,0,2][:n]
    box=env.objects[1]
    solver=env.sim.backend_manager._solver;names=[solver.mj_model.geom(i).name for i in range(solver.mj_model.ngeom)]
    prop_masks=[np.array([f'/Object{k}/' in v for v in names]) for k in active_ids]
    ground=np.array(['/GroundPlane/' in v for v in names])
    robotgeom=np.array(['/Robot/' in v for v in names])
    def group(path):
        for side in ('L','R'):
            base=side+'_hand_base_link'
            if base in path.split('/'):
                seg=path.split('/')
                parts=[v for v in seg[seg.index(base)+1:] if v.startswith(side+'_') and not v.startswith(base+'_')]
                return parts[-1] if parts else side+'_palm'
    handmask=np.array([[group(v)==g for v in names] for g in main.contact_signed_names])
    assert np.all(handmask.any(1)) and all(m.any() for m in prop_masks) and ground.any()
    forceids=wp.array(list(range(solver.mjw_data.contact.geom.shape[0])),dtype=wp.int32,device=dev);forces=wp.zeros(len(forceids),dtype=wp.spatial_vector,device=dev)
    visual,visual_data,base,vjoint,objadr,vbox,vhands=setup_visual(env.joint_names)
    active=0;hop=0;trace=[];all_trace=[];roles=[];violations=np.zeros(n,dtype=int)
    record('initial')
    if is_gather:
        initial_boxes=all_boxes();start_error=np.linalg.norm(initial_boxes[:,:2]-np.asarray(sc['starts'])[:,:2],axis=1)
        save(d/'initial_audit.json',dict(requested=sc['starts'],measured=initial_boxes.tolist(),root=poses()[1].tolist(),max_xy_error_m=float(max(start_error)),reset_revision=sc.get('reset_revision')))
        if sc.get('reset_revision')==2 and max(start_error)>.01:
            raise ValueError('settled scatter poses differ from registered reset; see initial_audit.json')
        from gather import pack_options
        observed=all_boxes();root=poses()[1]
        options=pack_options(observed,root)
        state=dict(seed=args.seed,task='Choose cluster centre, tight slot allocation, optional stationary anchor and visit order. Prefer few feasible hops, supported transfers and far side first.',root=root.tolist(),objects=observed.tolist(),scatter=sc['layout'])
        selected=choose(d,'cluster',args.mode,state,options)
        order=selected['order'];anchor=selected['anchor'];goals=np.array(selected['goals'])
        sc.update(goals=goals.tolist(),centres=[center(g,OFFSET).tolist() for g in goals],anchor=anchor)
        save(d/'scenario.json',sc)
    else:
        order=list(range(n))
    targets=[center(g,OFFSET) for g in goals]
    histories=[[] for _ in goals]; failure=None
    for serial in range(1,n+1):
        state=snapshot(); state['remaining']=order[serial-1:]
        menu=permutations(state,state['remaining'])
        order[serial-1:]=choose(d,'order'+str(serial),args.mode,state,menu)['order']
        active=order[serial-1]
        box=env.objects[active_ids[active]];boxgeom=prop_masks[active]
        env.active_object[:]=active_ids[active];env._update_hand_contact()
        previous=None
        for hop in range(1,11):
            op,rp,_=poses()
            obstacles=[center(p,OFFSET)[:2] for i,p in enumerate(all_boxes()) if i!=active]
            options=routes(op,rp,goals[active],11-hop,obstacles,previous)
            live=dict(snapshot(),object_index=active,object_ordinal=serial,hop=hop,previous=previous)
            route=choose(d,f'object{serial}_hop{hop}',args.mode,live,options)
            name=route['actions'][0];turn=route['steering_rad'][0];m=align(name,op)
            steer_reference(m,0,m.num_frames,offset,turn)
            h=dict(clip=name,turn=turn,start=op.tolist(),root=rp.tolist(),plan=route)
            histories[active].append(h)
            before=violations.copy()
            if (is_gather or args.mode=='grid_fixed') and serial>1 and hop==1:
                from walk_grid import walk
                h['walk']=walk(m,env,ctrl,amp_step,record,control_gains,kp,kd,all_boxes()[:,:2],touching)
            else:
                h['walk']=approach(m)
            stage=None
            if not h['walk']['pass_entry'] or (violations!=before).any():
                stage='handoff' if h['walk']['xy']<.2 or h['walk']['contacts'] else 'walk_back'
            if not stage:
                h['track']=tracking(m)
                if not h['track']['lift'] or (violations!=before).any():
                    stage='carry' if h['track']['raised_contact']>=10 else 'pickup'
            if not stage:
                h['release']=release(m)
                if not h['release']['placed'] or (violations!=before).any():stage='place'
            if not stage:
                landed=poses()[0];h['landed']=landed.tolist()
                h['position_error']=float(np.linalg.norm(center(landed,OFFSET)-targets[active]))
                h['yaw_error']=abs(wrap(yaw(landed)-yaw(goals[active])))
                if h['position_error']<=.25 and h['yaw_error']<=np.pi/12:break
                previous=name
                if hop==10:stage='place'
            if stage:
                failure=dict(stage=stage,ordinal=serial,object=active,hop=hop)
                break
        if failure:break
    np.savez_compressed(out/'trace.npz',phase=[x[0] for x in trace],hop=[x[1] for x in trace],role=roles,objects=np.array(all_trace),root=[x[3] for x in trace],joint=[x[4] for x in trace],names=env.joint_names)
    save(out/'result.json',dict(order=order,histories=histories,anchor=anchor,failure=failure,violations=violations.tolist(),host=os.uname().nodename,pid=os.getpid()))
