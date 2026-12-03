"""Full bimanual RoboTwin trajectories in the published LeRobot v3 format.

This module holds the robot-side EGO geometry: URDF forward kinematics to
end-effector (virtual-gripper) poses and the ICT29 context encoding. The
world-model training datasets built on top of it are not part of this release.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .ict_context import normalize_ict
from .skeleton_data import poses9, invert_poses

PROTOCOL = 'robotwin-bimanual-lerobot-v3-20hz-v1'
REFERENCE_ID = 3


class AlohaKinematics:
    """URDF forward kinematics in the common robot footprint coordinate frame."""
    def __init__(self, urdf, config):
        import yaml
        self.config = yaml.safe_load(Path(config).read_text())
        xml = ET.parse(urdf).getroot()
        self.joints = {j.get('name'): j for j in xml.findall('joint')}
        self.by_child = {j.find('child').get('link'): j for j in xml.findall('joint')}
        self.chains = {}
        for index, arm in enumerate(('left', 'right')):
            names = self.config['arm_joints_name'][index]
            if len(names) != 6:
                raise ValueError('Expected six arm joints plus one gripper')
            chain, link = [], self.config['move_group'][index]
            while link in self.by_child:
                j = self.by_child[link]
                origin = j.find('origin')
                xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                transform = np.eye(4)
                transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
                transform[:3, 3] = xyz
                axis = j.find('axis')
                axis = np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.zeros(3)
                kind = j.get('type')
                if kind != 'fixed' and j.get('name') not in names:
                    raise ValueError('Unexpected unobserved moving joint in the TCP chain')
                chain.append((transform, kind, axis, names.index(j.get('name')) if j.get('name') in names else None))
                link = j.find('parent').get('link')
            if link != 'footprint':
                raise ValueError('Expected the common Aloha footprint root')
            self.chains[arm] = list(reversed(chain))
        self.orientation = np.asarray(self.config['global_trans_matrix']) @ np.asarray(self.config['delta_matrix'])
        self.bias = float(self.config['gripper_bias'])

    def tcp(self, joints, arm):
        q = np.asarray(joints, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
            raise ValueError('Expected finite [time,6] joint angles in radians')
        pose = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        for origin, kind, axis, index in self.chains[arm]:
            pose = pose @ origin
            if kind != 'fixed':
                motion = np.broadcast_to(np.eye(4), pose.shape).copy()
                if kind in ('revolute', 'continuous'):
                    motion[:, :3, :3] = Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
                elif kind == 'prismatic':
                    motion[:, :3, 3] = q[:, index, None] * axis
                else:
                    raise ValueError('Unsupported joint type')
                pose = pose @ motion
        pose[:, :3, :3] = pose[:, :3, :3] @ self.orientation
        pose[:, :3, 3] += pose[:, :3, :3] @ np.array([self.bias, 0., 0.])
        return pose.astype(np.float32)


VIEW_ORDER = ('head', 'left_wrist', 'right_wrist')


def context(geometry, selected, stats):
    poses = geometry['tcp'][selected]
    ict = np.zeros((len(selected), 8, 29), np.float32)
    valid = np.zeros((len(selected), 8), bool)
    valid[:, :2] = True
    ict[:, :2, 0] = [1, 2]
    ict[:, :2, 1:10] = poses9(poses)
    for hand, begin in [(0, 10), (1, 19)]:
        relative = invert_poses(poses) @ poses[:, hand:hand+1]
        ict[:, :2, begin:begin+9] = poses9(relative)
    ict[:, :2, 28] = geometry['closed'][selected]
    return normalize_ict(ict, valid, stats), valid


def decode_clip(path, timestamps):
    import av
    import torch
    # Times are native 30 Hz frame times; duplicates represent explicit padding.
    unique, inverse = np.unique(timestamps, return_inverse=True)
    if not len(unique) or not np.isfinite(unique).all() or unique[0] < 0:
        raise ValueError('Expected nonnegative finite video timestamps')
    frames=[];next_index=0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        container.seek(int(unique[0] / stream.time_base), stream=stream,
                       any_frame=False, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Video frame has no native timestamp')
            stamp = float(frame.pts * stream.time_base)
            if stamp < unique[next_index]-.002:
                continue
            if abs(stamp-unique[next_index])>.002:
                raise ValueError('Requested RGB frame is missing or off the native clock')
            frames.append(frame.to_ndarray(format='rgb24'))
            next_index+=1
            if next_index==len(unique):
                break
    if len(frames)!=len(unique):
        raise ValueError('Requested RGB frame is missing or off the native clock')
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
    video = torch.nn.functional.interpolate(video, (256, 256), mode='area')
    return video[inverse].mul(255).round().clamp(0,255).to(torch.uint8).numpy()

