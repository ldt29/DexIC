"""Legacy scalar reference clock continuation, independent of rolling buffer."""
import json
from pathlib import Path
import torch


def install_clock(env,loop,checkpoint,origin,metadata_path):
    """origin is a callable returning the global reference frame at buffer0.

    Continue the original training clock through the prefix/carry and hold at
    the last trained carry frame after its finite support ends. No per-window
    normalization and no wrap. This is an explicit input contract, not a new
    observation feature or weight update.
    """
    specs=json.loads(Path(metadata_path).read_text());name=str(checkpoint)
    inherited=None
    candidate=Path(metadata_path).parent/'adapt/SPEC.json'
    if 'adapt' in Path(checkpoint).parts and candidate.exists():
        inherited=json.loads(candidate.read_text())['source_checkpoint'];name=inherited
    if '116500' in name:
        s=specs['loop116500'];offset=-45+s['clip_start'];cap=s['clip_start']+655
    elif '108000' in name:
        s=specs['source108000'];offset=s['clip_start'];cap=s['clip_start']+loop.end
    elif '087000' in name:
        s=specs['empty87000'];offset=s['clip_start'];cap=s['clip_start']+loop.end
    else:raise ValueError('Clock contract requires identified training library')
    denominator=max(s['total_frames']-1,1)
    original=env.state
    def state():
        st=original();obj=st[6].clone();g=env.f.to(obj.dtype)+origin();obj[:,-1]=(g+offset).clamp(min=s['clip_start'],max=cap)/denominator
        return (*st[:6],obj,*st[7:])
    env.state=state
    return dict(mode='training elapsed global clock, saturates at end of trained carry; continuous, independent of rolling buffer',
                training_library=s,offset=offset,cap_frame=cap,denominator=denominator,
                cap_value=cap/denominator,physics_state_modified=False,contract_inherited_from=inherited)


def training_clock(frame,carry_end):
    """Same original-clock continuation, including the optional placement tail."""
    f=frame.to(torch.float32)
    return torch.where(f<=carry_end,f.clamp(max=655),655+(f-carry_end)).clamp(0,795)/795
