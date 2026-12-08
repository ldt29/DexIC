"""Fixed, object-class Dex5 enclosing templates for the merged hand-opt v8 layer.

Template endpoints are expressed as fractions of the measured active-joint
limits.  A segment has one searched scalar flexion ``s``; its class endpoint,
thumb opposition, and object-relative wrist pose stay fixed for the hold.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    template_id: str
    flexion: tuple[tuple[float, float], ...]  # thumb, index, middle, ring, little; proximal/middle
    thumb_yaw_lr: tuple[float, float]
    thumb_roll_lr: tuple[float, float]
    finger_spread: tuple[float, float, float, float]  # index, middle, ring, little
    description: str


TEMPLATES = {
    "power_wrap": Template(
        "dex5_power_wrap_v1",
        ((0.42, 0.38), (0.58, 0.48), (0.60, 0.50), (0.56, 0.46), (0.50, 0.40)),
        (-0.18, 0.18), (-0.66, 0.66), (-0.10, -0.03, 0.03, 0.09),
        "Four fingers curve around a handle or cylinder; thumb opposes the index/middle pair."),
    "large_box_palm_support": Template(
        "dex5_large_box_palm_support_v1",
        ((0.24, 0.18), (0.20, 0.16), (0.18, 0.14), (0.16, 0.12), (0.14, 0.10)),
        (-0.10, 0.10), (-0.42, 0.42), (-0.04, -0.01, 0.01, 0.04),
        "Broad palm support with shallow finger flexion along a large face."),
    "precision_tripod": Template(
        "dex5_precision_tripod_v1",
        ((0.52, 0.42), (0.56, 0.45), (0.38, 0.28), (0.12, 0.08), (0.08, 0.06)),
        (-0.25, 0.25), (-0.92, 0.92), (-0.04, -0.01, 0.04, 0.08),
        "Thumb and index/middle form a small-object tripod; remaining fingers stay relaxed."),
    "flat_pinching": Template(
        "dex5_flat_pinching_v1",
        ((0.46, 0.36), (0.30, 0.22), (0.12, 0.08), (0.06, 0.04), (0.04, 0.03)),
        (-0.30, 0.30), (-0.88, 0.88), (-0.02, 0.00, 0.02, 0.04),
        "Thumb and index close across a thin edge while the other fingers remain open."),
    "hook": Template(
        "dex5_hook_v1",
        ((0.30, 0.22), (0.68, 0.58), (0.70, 0.60), (0.68, 0.58), (0.62, 0.52)),
        (-0.08, 0.08), (-0.38, 0.38), (-0.08, -0.02, 0.02, 0.08),
        "Four fingers hook over a top handle; the thumb rests in light opposition."),
}


def classify_object(object_name: str) -> tuple[str, str]:
    """Return the stable template class and mapping rationale for a bank object."""
    name = str(object_name).strip().lower().replace("-", "_").replace(" ", "_")
    # Keep this ordered: a suitcase is handled as a top-handle hook even though
    # it may also be described as a box-like object in its source metadata.
    if any(x in name for x in ("suitcase", "bag", "handbag", "tote", "backpack")):
        return "hook", "handle-bearing bag/suitcase category"
    if any(x in name for x in ("bat", "barbell", "broom", "mop", "rod", "handle", "pan", "cylind")):
        return "power_wrap", "cylindrical or narrow-handle category"
    if any(x in name for x in ("book", "laptop", "monitor", "screen", "tablet", "folder", "paper")):
        return "flat_pinching", "thin/flat edge category"
    if any(x in name for x in ("largebox", "box", "printer", "sofa", "chair", "table", "cabinet", "dresser")):
        return "large_box_palm_support", "large face/palm-support category"
    if any(x in name for x in ("cup", "bowl", "kettle", "camera", "bottle", "mug", "apple", "fruit")):
        return "precision_tripod", "small-object precision category"
    return "power_wrap", "unlisted object mapped to general enclosing wrap"


def endpoint_for_layout(layout, template_class: str, side: str, open_x=None):
    """Build one fixed active-joint endpoint from the class template and limits."""
    template = TEMPLATES[template_class]
    import numpy as np
    # Pass the actual model neutral pose from the runner.  The fallback is the
    # Dex5 MJCF zero pose and is used only by standalone template inspection.
    x0 = (np.zeros(len(layout.names), dtype=np.float64) if open_x is None
          else np.asarray(open_x, dtype=np.float64).copy())
    close = x0.copy()
    finger_index = {"2": 1, "3": 2, "4": 3, "5": 4}
    for j, joint in enumerate(layout.names):
        if "Pitch_" in joint:
            part = joint.split("Pitch_", 1)[1]
            if part.startswith("13"):
                digit, phase = 0, 0
            elif part.startswith("14"):
                digit, phase = 0, 1
            elif part[:1] in finger_index:
                digit = finger_index[part[0]]
                phase = 0 if part[1:2] == "2" else 1
            else:
                continue
            fraction = template.flexion[digit][phase]
            close[j] = layout.lower[j] + fraction * (layout.upper[j] - layout.lower[j])
        elif "Roll_" in joint or "Link_41" in joint:
            part = joint.rsplit("_", 1)[-1]
            digit = next((finger_index[ch] for ch in part[:1] if ch in finger_index), None)
            if digit is not None:
                spread = template.finger_spread[digit - 1]
                close[j] = float(spread) * (-1.0 if side == "right" else 1.0)
    return close


def thumb_shape(layout, template_class: str, side: str) -> dict[str, float]:
    template = TEMPLATES[template_class]
    i = 0 if side == "left" else 1
    result = {}
    for name in layout.names:
        if "Yaw_11" in name:
            result[name] = float(template.thumb_yaw_lr[i])
        elif "Roll_12" in name:
            result[name] = float(template.thumb_roll_lr[i])
    return result

