"""Runs in the tomobar environment, not in Dragonfly:  python worker.py JOB.json

Reads a file, or runs one operator the way Tomviz does, in the environment that the operator
names. Arrays go through .npy files in Dragonfly's order (z or tilt, y, x); lengths are in nm.
"""
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

SYSTEM_PATH = os.environ.get('PATH', '')
UNITS = {'m': 1e9, 'mm': 1e6, 'um': 1e3, 'u_m': 1e3, '\u00b5m': 1e3, 'nm': 1.0, 'n_m': 1.0,
         'a': 0.1, 'angstrom': 0.1}


def write_result(folder, outputs):
    """outputs: [(port, Dataset)]"""
    listed = []
    for port, data in outputs:
        angles = data.tilt_angles
        for name in data.scalars_names:
            a = np.asarray(data.scalars(name))
            if a.ndim != 3:
                print('  %s is not 3D and was skipped' % name)
                continue
            if a.dtype not in (np.uint8, np.uint16):
                a = a.real.astype(np.float32)
            path = Path(folder) / ('out_%d.npy' % len(listed))
            np.save(path, np.ascontiguousarray(a.transpose(2, 1, 0)))
            tilts = angles is not None and len(angles) == a.shape[2]
            listed.append({
                'port': port, 'name': name, 'file': str(path),
                'angles': np.asarray(angles, float).tolist() if tilts else None,
                'spacing': [float(v) for v in data.spacing] if data.spacing is not None else None})
    (Path(folder) / 'result.json').write_text(json.dumps(listed), encoding='utf-8')


def nm_per_unit(path):
    """EMD files name their length unit; Tomviz writes nanometers."""
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            unit = f['data/tomography/dim3'].attrs['units']
    except (OSError, KeyError):
        return 1.0
    unit = np.ravel(unit)[0]
    unit = (unit.decode() if isinstance(unit, bytes) else str(unit)).strip('[] ').lower()
    if unit not in UNITS:
        print('  unknown length unit "%s": taken as nm' % unit)
    return UNITS.get(unit, 1.0)


def load(job):
    from tomviz_pipeline.dataset import Dataset
    path = Path(job['path'])
    if path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        stack = tifffile.imread(path)
        if stack.ndim != 3:
            raise ValueError('Expected a 3D TIFF stack, got shape %s' % (stack.shape,))
        data = Dataset({path.stem: stack.transpose(2, 1, 0)}, path.stem)
    elif path.suffix.lower() in ('.mrc', '.rec', '.map'):
        stack, spacing = read_mrc(path)
        data = Dataset({path.stem: stack.transpose(2, 1, 0)}, path.stem)
        data.spacing = spacing
        print('Voxel size %s nm' % ', '.join('%.4g' % v for v in spacing))
    else:
        from tomviz_pipeline.io.emd import load_dataset
        data = load_dataset(path)
        if data.spacing is not None:
            data.spacing = [v * nm_per_unit(path) for v in data.spacing]
    print('%s: %s, arrays %s' % (path.name, data.active_scalars.shape,
                                 ', '.join(data.scalars_names)))
    return [('volume', data)]


def read_mrc(path):
    """(array z, y, x; voxel size x, y, z in nm). Lengths in MRC files are in angstrom."""
    import struct
    with open(path, 'rb') as f:
        h = f.read(1024)
    order = '>' if h[212:214] == b'\x11\x11' else '<'
    nx, ny, nz, mode = struct.unpack(order + '4i', h[:16])
    types = {0: 'i1', 1: 'i2', 2: 'f4', 6: 'u2', 12: 'f2'}
    if mode not in types or min(nx, ny, nz) < 1:
        raise ValueError('This kind of MRC file is not supported (mode %d)' % mode)
    kind, low, high = types[mode], *struct.unpack(order + '2f', h[76:84])
    if mode == 0 and high > 127:            # FIB-SEM programs write unsigned bytes
        kind = 'u1'
    extra = struct.unpack(order + 'i', h[92:96])[0]
    a = np.memmap(path, np.dtype(order + kind), 'r', 1024 + extra, (nz, ny, nx))
    cells, size = struct.unpack(order + '3i', h[28:40]), struct.unpack(order + '3f', h[40:52])
    spacing = [s / m / 10 if m > 0 and s > 0 else 1.0 for s, m in zip(size, cells)]
    return a, spacing


def dataset(spec):
    from tomviz_pipeline.dataset import Dataset
    arrays = {a['name']: np.asfortranarray(np.load(a['file']).transpose(2, 1, 0))
              for a in spec['arrays']}
    data = Dataset(arrays, spec['arrays'][0]['name'])
    data.spacing = spec['spacing']
    if spec.get('angles') is not None:
        data.tilt_angles = np.asarray(spec['angles'], float)
        data.tilt_axis = 2
    return data


class Log(logging.Handler):
    """Problems at once; what the operator's process wrote only if it fails."""
    def __init__(self):
        super().__init__()
        self.details = []

    def emit(self, record):
        if record.levelno >= logging.WARNING:
            print(record.getMessage(), flush=True)
        else:
            self.details.append(record.getMessage())


def run(job):
    from tomviz_pipeline.core import Pipeline, PortData, SourceNode
    from tomviz_pipeline.external import ExternalNodeExecutor
    from tomviz_pipeline.nodes import register_builtins
    from tomviz_pipeline.nodes.scriptable import ScriptableNode
    register_builtins()
    path = Path(job['operator'])
    spec = json.loads(path.read_text(encoding='utf-8'))
    spec.pop('environment_of', None)
    env = job.get('environment') or spec.pop('tomviz_pipeline_env', None) or sys.prefix
    folders = [env] + [os.path.join(env, *p) for p in (('Library', 'bin'), ('Scripts',), ('bin',))]
    os.environ['PATH'] = os.pathsep.join(folders + [SYSTEM_PATH])
    node = ScriptableNode(spec, path.with_suffix('.py').read_text(encoding='utf-8'))
    node.set_parameters(**job['parameters'])
    node.output_written.connect(lambda _node, text: print(text, end='', flush=True))
    pipeline, source = Pipeline(), SourceNode()
    kinds = {p['name']: p['type'] for p in spec.get('inputs') or []}
    pipeline.add_node(source)
    pipeline.add_node(node)
    for port in node.input_ports():
        kind = kinds.get(port.name, 'ImageData')
        out = source.add_output(port.name, kind)
        pipeline.create_link(out, port)
        given = job['inputs'].get(port.name) or next(iter(job['inputs'].values()))
        out.set_data(PortData(dataset(given), kind))
    executor = ExternalNodeExecutor(env)
    node.node_executor = executor
    if executor.find_cli_executable() is None:
        raise RuntimeError('tomviz-pipeline not found in the environment %s' % env)

    stop, canceled = threading.Event(), threading.Event()

    def watch():
        while not stop.wait(0.3):
            if os.path.exists(job['cancel']):
                canceled.set()
                node.cancel_execution()
                executor.cancel(node)
                return
    threading.Thread(target=watch, daemon=True).start()
    log, logger = Log(), logging.getLogger('tomviz_pipeline')
    logger.setLevel(logging.DEBUG)
    logger.addHandler(log)
    try:
        ok = executor.execute(node)
    finally:
        stop.set()
    if canceled.is_set():
        print('Canceled')
        sys.exit(2)
    outputs = [(p.name, p.data().payload) for p in node.output_ports() if p.has_data()] if ok else []
    outputs = [(name, d) for name, d in outputs if hasattr(d, 'scalars_names')]
    if not outputs:
        print('\n'.join(log.details))
        reasons = re.findall(r'^\w*(?:Error|Exception|Canceled): .+$', '\n'.join(log.details), re.M)
        print('\nThe operator failed. ' + (reasons[-1] if reasons else 'See the messages above.'))
        sys.exit(1)
    return outputs


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    for name in ('TEMP', 'TMP'):             # the temporary files go away with the folder, also if stopped
        os.environ[name] = job['folder']
    start = time.time()
    outputs = load(job) if job['action'] == 'load' else run(job)
    write_result(job['folder'], outputs)
    print('Finished in %.0f s' % (time.time() - start))


if __name__ == '__main__':
    main()
