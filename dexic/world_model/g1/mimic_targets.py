"""Weave target mapping; independent of simulator and tensor library.

Input values are already processed absolute position targets, not raw actions.
The result does not impose a hard kinematic constraint on measured positions.
"""

def mimic_table():
    table = {}
    for side in ('L', 'R'):
        for finger in ('index', 'middle', 'ring', 'pinky'):
            table[f'{side}_{finger}_intermediate_joint'] = (f'{side}_{finger}_proximal_joint', 1.0, 0.0)
        table[f'{side}_thumb_intermediate_joint'] = (f'{side}_thumb_proximal_pitch_joint', 1.6, 0.0)
        table[f'{side}_thumb_distal_joint'] = (f'{side}_thumb_proximal_pitch_joint', 2.4, 0.0)
    return table


def expand_targets(targets):
    """Return a copy with 12 mimic targets from named processed driver targets."""
    table = mimic_table()
    overlap = set(table) & set(targets)
    if overlap:
        raise ValueError(f'mimic targets must not be policy actions: {sorted(overlap)}')
    result = dict(targets)
    for joint, (driver, multiplier, offset) in table.items():
        result[joint] = targets[driver] * multiplier + offset
    return result


def action_joint_names(body_names):
    """29 ordered body joints followed by six independent joints per hand."""
    hand = []
    for side in ('L', 'R'):
        hand += [f'{side}_{finger}_proximal_joint' for finger in ('index', 'middle', 'ring', 'pinky')]
        hand += [f'{side}_thumb_proximal_yaw_joint', f'{side}_thumb_proximal_pitch_joint']
    if len(body_names) != 29 or len(set(body_names)) != 29:
        raise ValueError('expected 29 distinct body joints')
    return list(body_names) + hand


def expand_action_targets(processed, joint_names, body_names):
    """Expand (...,41) *processed position targets* into articulation joint order.

    Caller owns action scaling, offsets, and any joint limits. This is not a
    simulator constraint, and does not guarantee measured joints follow exactly.
    Supports numpy arrays and torch tensors without importing either library.
    """
    actions = action_joint_names(body_names)
    if processed.shape[-1] != len(actions):
        raise ValueError('expected 41 processed targets')
    if len(joint_names) != 53 or len(set(joint_names)) != 53:
        raise ValueError('expected 53 distinct articulation joints')
    indices = {name: i for i, name in enumerate(actions)}
    mimic = mimic_table()
    expected = set(actions) | set(mimic)
    if set(joint_names) != expected:
        raise ValueError(f'articulation joint mismatch: missing={expected-set(joint_names)}, extra={set(joint_names)-expected}')
    out = processed.new_zeros((*processed.shape[:-1], 53)) if hasattr(processed, 'new_zeros') else __import__('numpy').zeros((*processed.shape[:-1], 53), dtype=processed.dtype)
    for j, name in enumerate(joint_names):
        if name in indices:
            out[..., j] = processed[..., indices[name]]
        else:
            driver, scale, offset = mimic[name]
            out[..., j] = processed[..., indices[driver]] * scale + offset
    return out
