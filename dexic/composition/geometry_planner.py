"""Shared, measured-state geometric and LLM planner selection (GEO vs Fixed vs GPT)."""
import itertools
from pathlib import Path
import numpy as np

from dexic.composition.common import save
from dexic.composition.geometry import center, obstacle_cost

DEFAULT_OBJECT_OFFSET = np.zeros(3, dtype=float)


def permutations(snapshot, remaining, offset=DEFAULT_OBJECT_OFFSET):
    starts = [center(np.asarray(pose), offset)[:2] for pose in snapshot['objects']]
    goals = np.asarray(snapshot['target_centres'])[:, :2]
    options = []
    for permutation in itertools.permutations(sorted(remaining)):
        locations = list(starts)
        robot = np.asarray(snapshot['root'][:2])
        walk = obstruction = 0.0
        for index in permutation:
            obstacles = [point for other, point in enumerate(locations) if other != index]
            pickup = locations[index]
            walk += float(np.linalg.norm(pickup - robot))
            obstruction += obstacle_cost(robot, pickup, obstacles) + obstacle_cost(pickup, goals[index], obstacles)
            locations[index] = robot = goals[index]
        options.append(dict(order=list(permutation), walk_m=walk, obstruction=obstruction))
    return options


def choose(directory, key, mode, state, options, llm_chooser=None):
    def geo_cost(option):
        if 'order' in option:
            return option['walk_m'] + 6 * option['obstruction']
        return (4 * (not option['within_goal']) + option['predicted_center_error']
                + 0.45 * option['predicted_yaw_error'] + 0.16 * len(option['actions'])
                + 2 * option['obstruction'] + 0.035 * option['walk_cost'])
    def executed(option):
        if 'order' in option:
            return option['order'][0]
        return [option['actions'][0], option['steering_rad'][0], option['predicted_centres'][0]]
    geo = min(options, key=geo_cost)
    fixed = options[0]
    path = Path(directory) / 'plans' / key
    path.mkdir(parents=True, exist_ok=True)
    if mode == 'gpt' and len(options) > 1 and llm_chooser is not None:
        selected = llm_chooser(directory, key, mode, state, options)
    else:
        selected = geo if mode == 'geo' else fixed
    assert selected in options
    save(path / 'comparison.json', dict(state=state, options=options, selected=executed(selected),
         fixed=executed(fixed), geo=executed(geo), selected_plan=selected, geo_plan=geo,
         fixed_plan=fixed, forced=len(options) == 1))
    return selected
