"""Dragonfly channels to and from the worker. Dragonfly measures in meters, the operators in nm."""
import json

import numpy as np
from ORSModel import createChannelFromNumpyArray

ANGLES, GEOMETRY, ARRAY = 'HXN_TILT_ANGLES', 'HXN_GEOMETRY', 'HXN_ARRAY'
STEPS, HISTORY = 'HXN_STEPS', 'HXN_HISTORY'


def shape_of(channel):
    return channel.getZSize(), channel.getYSize(), channel.getXSize()


def _info(channel, tag):
    try:
        return json.loads(channel.getUserInfo(tag) or 'null')
    except ValueError:
        return None


def get_angles(channel):
    angles = _info(channel, ANGLES)
    return angles if angles and len(angles) == channel.getZSize() else None


def set_angles(channel, angles):
    channel.setUserInfo(ANGLES, json.dumps([float(a) for a in angles]))


def get_geometry(channel):
    """Axis and transforms found earlier; not after cropping, which would shift them."""
    geometry = _info(channel, GEOMETRY) or {}
    return geometry if geometry.get('shape') == list(shape_of(channel)) else {}


def set_geometry(channel, geometry):
    channel.setUserInfo(GEOMETRY, json.dumps(geometry))


def get_steps(channel):
    """Numbers of the operators that made this dataset, in order."""
    return _info(channel, STEPS) or []


def set_steps(channel, steps):
    channel.setUserInfo(STEPS, json.dumps(steps))


def get_history(channel):
    """The same steps with their settings, or None if the settings of some are not known."""
    history = _info(channel, HISTORY) or []
    return history if len(history) == len(get_steps(channel)) else None


def set_history(channel, history):
    channel.setUserInfo(HISTORY, json.dumps(history))


def array_name(channel):
    return channel.getUserInfo(ARRAY) or channel.getTitle()


def export(channels, folder, port, angles=None):
    """Write channels of one shape as the arrays of one input; the first is the active one."""
    first, arrays, used = channels[0], [], set()
    for i, channel in enumerate(channels):
        if shape_of(channel) != shape_of(first):
            raise ValueError('"%s" and "%s" have different sizes'
                             % (channel.getTitle(), first.getTitle()))
        name = base = array_name(channel)
        n = 2
        while name in used:
            name, n = '%s_%d' % (base, n), n + 1
        used.add(name)
        path = folder / ('in_%s_%d.npy' % (port, i))
        np.save(path, np.array(channel.getNDArray()))
        arrays.append({'name': name, 'file': str(path)})
    spacing = [1e9 * v for v in (first.getXSpacing(), first.getYSpacing(), first.getZSpacing())]
    return {'arrays': arrays, 'spacing': spacing,
            'angles': [float(a) for a in angles] if angles is not None else None}


def create(item, title):
    """Channel from one entry of the worker's result.json."""
    channel = createChannelFromNumpyArray(np.load(item['file']))
    channel.setTitle(title)
    channel.setUserInfo(ARRAY, item['name'])
    if item['spacing']:
        x, y, z = item['spacing']
        if item['angles']:              # the third axis is the tilt: any thickness will do
            z = x
        channel.setXSpacing(x * 1e-9)
        channel.setYSpacing(y * 1e-9)
        channel.setZSpacing(z * 1e-9)
    if item['angles']:
        set_angles(channel, item['angles'])
    return channel
