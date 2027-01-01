"""Executor order and logical limits shared by simulation and RAW replay."""
import numpy as np

NAMES = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper']
JOINTS = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'grip']


def limits_from_snapshot(config):
    servos = config['executor_servos']
    if servos['joint_names'] != NAMES or len(servos['ids']) != 7 or len(set(servos['ids'])) != 7:
        raise ValueError('Expected executor columns j1..j6, gripper in this order')
    limits = []
    for sid in servos['ids']:
        cal = config['servo_calibration'][str(sid)]
        # Only reverse endpoints. Recorded state and action already use logical radians.
        direction = -1 if cal.get('reverse') else 1
        if cal['range_enc'] <= 0 or cal['range_rad'] <= 0 or cal['min_enc'] >= cal['max_enc']:
            raise ValueError('Invalid recorded joint limits')
        limits.append(sorted((cal[key] - cal['zero_pos']) / cal['range_enc'] * cal['range_rad'] * direction
                             for key in ('min_enc', 'max_enc')))
    bounds = np.array(limits)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('Invalid recorded joint limits')
    return bounds
