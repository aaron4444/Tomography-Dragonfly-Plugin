"""The operators, tilt angles and environment. No Qt and no Dragonfly in here."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SETTINGS = Path.home() / '.hxn_tomography_dragonfly.json'
SECTIONS = ('1', '2', '3', '5')         # pre-processing, alignment, reconstruction, superlattice
HIDDEN = ('code_dir', 'plugin_dir')     # filled in by setup_operators.py, or at the start of a run
OWN = Path(__file__).with_name('own_operators')     # comes with the plugin
FIRST = 'ReconstructTiltedTV'

# Files an operator can write. Blank fields get a name in the folder of the run.
RUN_FILES = {'output_dir': '', 'save_dir': '', 'save_transforms': 'transforms.npy',
             'save_report': 'report.json', 'diagnostics_png': 'diagnostics.png'}
# Files that a superlattice step hands on to the next ones
HANDED = {'lattice.npz': 'lattice_file', 'sites.npz': 'sites_file'}
# The steps after these go on with their volume; the other superlattice steps only look at it.
NEW_VOLUME = ('SuperlatticeLattice', 'SuperlatticeAlign')
# These neither move nor turn the frames, or keep the axis they were given.
KEEP_GEOMETRY = ('NormalizeProjections', 'NormalizeFrameSums', 'CleanTiltSeries', 'SCUNetDenoise',
                 'NAFNetRestore', 'ProbeDeconvolution', 'SelfAbsorption', 'FuseModalities',
                 'FuseHAADF', 'SparseInpainting', 'DiffusionFusion', 'FindRotationAxis',
                 'FindRotationCenter')


# ---------------------------------------------------------------- settings

def load_settings():
    settings = {'repo': '',
                'results': str(Path.home() / 'Documents' / 'Dragonfly Tomography')}
    try:
        settings.update(json.loads(SETTINGS.read_text(encoding='utf-8-sig')))
    except (OSError, ValueError):
        pass
    return settings


def save_settings(settings):
    SETTINGS.write_text(json.dumps(settings, indent=1), encoding='utf-8')


# ---------------------------------------------------------------- operators

class Operator:
    def __init__(self, path):
        self.path = Path(path)
        self.key = self.path.stem
        self.spec = json.loads(self.path.read_text(encoding='utf-8'))
        self.label = self.spec.get('label', self.key)
        self.parameters = [p for p in self.spec.get('parameters', []) if p['name'] not in HIDDEN]
        self.names = [p['name'] for p in self.parameters]
        self.uses_code = any(p['name'] == 'code_dir' for p in self.spec.get('parameters', []))
        self.ports = [p['name'] for p in self.spec.get('inputs') or [{'name': 'volume'}]]
        self.env = self.spec.get('tomviz_pipeline_env')
        self.superlattice = self.label.startswith('5')


def find_operators(repo):
    if not repo:
        raise ValueError('Click "Operators..." and choose your Tomviz-HXN-Functions folder.')
    folder = Path(repo) / 'local-operators'
    if not folder.is_dir():
        raise ValueError('No operators in %s. Choose the Tomviz-HXN-Functions folder and run its '
                         'setup_operators.py once.' % folder)
    found = {p.stem: Operator(p) for p in [*OWN.glob('*.json'), *folder.glob('*.json')]}.values()
    return sorted((o for o in found if o.label.startswith(SECTIONS)), key=lambda o: o.label)


def worker_environment(operators):
    """Root of the environment that starts operators: the one of the ToMoBAR operators."""
    for operator in operators:
        if operator.key == 'ReconstructToMoBAR' and operator.env:
            if (Path(operator.env) / 'python.exe').is_file():
                return operator.env
            raise ValueError('The tomobar environment is missing: %s' % operator.env)
    raise ValueError('ReconstructToMoBAR has no environment: rerun setup_operators.py')


def clean_environment(env, base=None):
    """Variables for a process in env. Dragonfly's own Python and Qt settings would break it."""
    base = dict(os.environ if base is None else base)
    dragonfly = next((v for k, v in base.items() if k.upper() == 'ORSPATH' and v), None)
    dragonfly = os.path.normcase(os.path.normpath(dragonfly)) if dragonfly else None
    out = {k: v for k, v in base.items()
           if not k.upper().startswith(('PYTHON', 'QT_', 'QML', 'ORS', 'MPL', 'NUMBA_', 'KMP_',
                                        'SSL_CERT'))}
    path = next((out.pop(k) for k in list(out) if k.upper() == 'PATH'), '')
    keep = [p for p in path.split(os.pathsep)
            if p and not (dragonfly and
                          os.path.normcase(os.path.normpath(p)).startswith(dragonfly))]
    own = [env] + [os.path.join(env, *p) for p in (('Library', 'bin'), ('Scripts',), ('bin',))]
    out['PATH'] = os.pathsep.join(own + keep)
    out.update(PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', PYTHONNOUSERSITE='1')
    return out


def fill_run_files(operator, values, folder):
    """Blank output files go into the folder of the run."""
    values = dict(values)
    for name, file in RUN_FILES.items():
        if name in operator.names and not str(values.get(name) or '').strip():
            values[name] = str(Path(folder) / file) if file else str(folder)
    return values


def geometry_after(operator, values, folder, before, shape):
    """What the next step needs to know about the frames: axis direction, axis file, transforms."""
    folder = Path(folder)
    out = {'shape': list(shape)}
    if operator.key in KEEP_GEOMETRY:
        out.update({k: v for k, v in before.items() if k != 'shape'})
    elif operator.key == 'GenfireAngularRefinement' and not values.get('manual_axis'):
        out['axis_file'] = values.get('axis_file', '')
    elif operator.key == 'ResampleSavedTransforms':
        out['transforms_file'] = values.get('transforms_file', '')
    if 'rotation_axis' in values:
        out['rotation_axis'] = values['rotation_axis']
    elif 'rotation_axis' in before and operator.key != 'transpose':
        out['rotation_axis'] = before['rotation_axis']
    if (folder / 'rotation_axis.json').is_file():
        out['axis_file'] = str(folder / 'rotation_axis.json')
    for name in ('transforms.npy', 'transforms_matching.npy'):
        if (folder / name).is_file():
            out['transforms_file'] = str(folder / name)
    return {k: v for k, v in out.items() if v not in ('', None)}


def handed_on(folder):
    """Lattice and sites that a superlattice step left in its folder."""
    return {name: str(Path(folder) / file) for file, name in HANDED.items()
            if (Path(folder) / file).is_file()}


def own_values(operator, repo, operators):
    """Settings of the operators in own_operators that are not in the form, and the environment."""
    values, env = {}, None
    if operator.path.parent == OWN:
        if operator.uses_code:
            values['code_dir'] = str(Path(repo) / 'tomo_recon')
        if any(p['name'] == 'plugin_dir' for p in operator.spec['parameters']):
            values['plugin_dir'] = str(OWN)
        other = operator.spec.get('environment_of')
        if other:
            path = Path(repo) / 'local-operators' / (other + '.json')
            if path.is_file():
                env = json.loads(path.read_text(encoding='utf-8')).get('tomviz_pipeline_env')
            if not env:
                raise ValueError('%s needs the environment of %s: see the README of '
                                 'Tomviz-HXN-Functions.' % (operator.label, other))
    return values, env


def fingerprint(operator):
    """Short hash of the code that runs, to tell later if it has changed."""
    files = [operator.path, operator.path.with_suffix('.py')]
    if operator.superlattice:
        files.append(OWN / 'superlattice.py')
    return hashlib.sha256(b''.join(f.read_bytes().replace(b'\r\n', b'\n') for f in files)).hexdigest()[:16]


# ---------------------------------------------------------------- tilt angles

def parse_angles(text, count):
    """count angles in degrees from 'first:last', a list of numbers, or a file."""
    text = text.strip().strip('"')
    if not text:
        raise ValueError('Enter the tilt angles: first:last (such as -90:90), a list, or a file.')
    if os.path.isfile(text):
        angles = _angles_from_file(text)
    elif text.count(':') == 1:
        try:
            first, last = (float(v) for v in text.split(':'))
        except ValueError:
            raise ValueError('Not a file, and not first:last: %s' % text) from None
        angles = np.linspace(first, last, count)
    else:
        try:
            angles = np.array([float(v) for v in text.replace(',', ' ').split()])
        except ValueError:
            raise ValueError('Not a file and not a list of angles: %s' % text) from None
    angles = np.asarray(angles, float).ravel()
    if len(angles) != count:
        raise ValueError('%d angles, but the dataset has %d slices (projections).'
                         % (len(angles), count))
    if not np.isfinite(angles).all():
        raise ValueError('Some tilt angles are not numbers.')
    return angles


def _angles_from_file(path):
    if path.lower().endswith('.npy'):
        return np.load(path, allow_pickle=False)
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = [[v.strip() for v in (row[0].split() if len(row) == 1 else row)]
                for row in csv.reader(f, delimiter='\t' if path.lower().endswith('.tsv') else ',')
                if any(v.strip() for v in row) and not row[0].lstrip().startswith('#')]
    if not rows:
        raise ValueError('No angles in %s' % path)
    try:
        numbers = [[float(v) for v in row] for row in rows]
    except ValueError:                                  # there is a header
        names = [v.lower() for v in rows[0]]
        column = next((i for i, v in enumerate(names)
                       if v.startswith(('theta', 'angle', 'tilt'))), None)
        if column is None:
            if len(names) > 1:
                raise ValueError('No column called theta, angle or tilt in %s' % path) from None
            column = 0
        return np.array([float(row[column]) for row in rows[1:]])
    if len(numbers[0]) > 1:
        raise ValueError('%s has %d columns and no header, so the angles are ambiguous'
                         % (path, len(numbers[0])))
    return np.array([row[0] for row in numbers])


def describe_angles(angles):
    return '%d angles, %g to %g degrees' % (len(angles), min(angles), max(angles))
