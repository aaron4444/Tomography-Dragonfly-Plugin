"""Pipelines: a list of steps with their settings, kept as a json file. No Qt in here.

A step is {'operator': key, 'label': ..., 'parameters': {...}} or {'segment': {...}}, and may have
'skip': true. An axis_file or transforms_file that is left out comes from the steps before it.
"""
import json
from pathlib import Path

from . import operators as O

FORMAT = 'HXN Tomography pipeline'
CARRIED = ('axis_file', 'transforms_file', 'lattice_file', 'sites_file')
SECOND = ('phase',)                     # second inputs that are chosen in the Pipeline tab
PRESETS = Path(__file__).with_name('presets')
SEGMENT = {'roi': 'ROI', 'pieces': 'Label connected pieces', 'separated': 'Separate touching objects'}
SEGMENT_DEFAULTS = {'make': 'roi', 'lower': 'otsu', 'upper': None, 'smallest': 20, 'distance': 5,
                    'dark_gaps': False}


# ---------------------------------------------------------------- steps

def operator_step(operator, values, geometry):
    """Step from the settings in the form, which holds the files found for the dataset."""
    check_operator(operator)
    values = dict(values)
    for name in CARRIED:
        if name in values and values[name] == geometry.get(name, ''):
            del values[name]
    return {'operator': operator.key, 'label': operator.label, 'parameters': values}


def check_operator(operator):
    if set(operator.ports[1:]) - set(SECOND):
        raise ValueError('%s needs a second dataset, so it can\'t be part of a pipeline.'
                         % operator.label)


def second_inputs(steps, operators):
    """Names of the second inputs that the ticked steps need."""
    ports = {o.key: o.ports[1:] for o in operators}
    return sorted({p for s in steps if not s.get('skip') for p in ports.get(s.get('operator'), [])})


def step_values(operator, step, geometry):
    """All settings for a run on a dataset with this geometry."""
    values = {p['name']: p.get('default') for p in operator.parameters}
    values.update({k: geometry.get(k, '') for k in CARRIED if k in values})
    values.update(step['parameters'])
    return values


def on_volume(operator):
    """Whether it goes on with a reconstruction; the others go back to the last tilt series."""
    outputs = operator.spec.get('outputs') or []
    return operator.label[0] == '1' and bool(outputs) and outputs[0]['type'] == 'ImageData'


def title(step):
    if 'segment' in step:
        return 'Segment: ' + SEGMENT[step['segment']['make']]
    return step['label']


def describe(step, operator=None):
    """What differs from the defaults."""
    if 'segment' in step:
        s = step['segment']
        text = 'from %s' % ('Otsu' if s['lower'] == 'otsu' else
                            'no limit' if s['lower'] is None else '%g' % s['lower'])
        text += ' to %s' % ('no limit' if s['upper'] is None else '%g' % s['upper'])
        text += '\nsmallest piece %d voxels' % s['smallest']
        if s['make'] == 'separated':
            text += '\nat %s, spacing %d voxels' % (
                'dark gaps' if s['dark_gaps'] else 'narrow places', s['distance'])
        return text
    if operator is None:
        return ''
    lines = []
    for p in operator.parameters:
        value = step['parameters'].get(p['name'], p.get('default'))
        if value != p.get('default') and not (value in ('', None) and not p.get('default')):
            for option in p.get('options') or []:
                value = next((k for k, v in option.items() if v == value), value)
            lines.append('%s: %s' % (p.get('label', p['name']), value))
    return '\n'.join(lines) or 'default settings'


def warnings(steps):
    """Orders and settings that are nearly always a mistake."""
    notes = []
    axes = {s['parameters']['rotation_axis'] for s in steps
            if not s.get('skip') and 'rotation_axis' in s.get('parameters', {})}
    turned = any(s.get('operator') == 'transpose' for s in steps)
    if len(axes) > 1 and not turned:
        notes.append('The steps have different settings for "Rotation axis lies along".')
    ticked = [s.get('operator') for s in steps if not s.get('skip')]
    if 'MatchXRFPhase' in ticked[1:]:
        notes.append('Matching XRF and phase should be the first step: the phase is taken as it '
                     'was measured.')
    return notes


# ---------------------------------------------------------------- files

def save(path, steps):
    Path(path).write_text(json.dumps({'format': FORMAT, 'version': 1, 'steps': steps}, indent=1),
                          encoding='utf-8')


def load(path, operators):
    """Steps of a file, checked against the operators here, and notes on what was adapted."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get('format') != FORMAT:
        raise ValueError('Not a pipeline of this panel: %s' % path)
    if data.get('version') != 1:
        raise ValueError('This pipeline was saved by a newer version of the plugin.')
    known, steps, notes = {o.key: o for o in operators}, [], []
    for number, step in enumerate(data.get('steps') or [], 1):
        step = dict(step)
        if 'segment' in step:
            step['segment'] = {**SEGMENT_DEFAULTS, **step['segment']}
            if step['segment']['make'] not in SEGMENT:
                raise ValueError('Step %d: unknown segmentation.' % number)
        else:
            operator = known.get(step.get('operator'))
            if operator is None:
                raise ValueError('Step %d needs the operator %s, which is not in your operators '
                                 'folder.' % (number, step.get('label') or step.get('operator')))
            check_operator(operator)
            given = step.get('parameters') or {}
            step['label'] = operator.label
            step['parameters'] = {k: v for k, v in given.items() if k in operator.names}
            unknown = sorted(set(given) - set(operator.names))
            if unknown:
                notes.append('Step %d: %s no longer exists and was left out.'
                             % (number, ', '.join(unknown)))
            missing = sorted(set(operator.names) - set(given) - set(CARRIED))
            if missing:
                notes.append('Step %d: the default is used for %s.' % (number, ', '.join(missing)))
        steps.append(step)
    if not steps:
        raise ValueError('There are no steps in %s' % path)
    if data.get('note'):
        notes.insert(0, data['note'])
    return steps, notes


def presets():
    """(name, path) of the pipelines that come with the plugin."""
    return [(json.loads(p.read_text(encoding='utf-8'))['name'], p)
            for p in sorted(PRESETS.glob('*.json'))]


# ---------------------------------------------------------------- steps of an existing dataset

def from_runs(title_, count, results, operators):
    """The count steps that made a dataset, read from the folders of the runs. For datasets made
    before the plugin kept the settings with them. Returns the steps and the folders."""
    known = {o.label: o for o in operators}
    folders = sorted((p for p in Path(results).glob('*_*') if (p / 'settings.json').is_file()),
                     key=lambda p: p.name, reverse=True)
    steps, used = [], []
    for folder in folders:                              # newest first, so parents come later
        if len(steps) == count:
            break
        try:
            log = (folder / 'log.txt').read_text(encoding='utf-8')
            settings = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if 'Created "%s"' % title_ not in log.splitlines():
            continue
        operator = known.get(settings['operator'])
        if operator is None:
            raise ValueError('The operator %s is not in your operators folder.' % settings['operator'])
        check_operator(operator)
        values = {k: v for k, v in settings['parameters'].items() if k in operator.names}
        for name in O.RUN_FILES:                        # these were filled in for that run
            if name in values and _inside(values[name], folder):
                values[name] = ''
        for name in CARRIED:
            if name in values and _inside(values[name], results):
                del values[name]
        steps.insert(0, {'operator': operator.key, 'label': operator.label, 'parameters': values})
        used.insert(0, folder.name)
        title_ = settings['dataset']
    if len(steps) < count:
        raise ValueError('The settings of some steps were not found in %s. Was a dataset renamed, '
                         'or a run folder removed?' % results)
    return steps, used


def _inside(path, folder):
    return bool(path) and Path(folder).resolve() in [Path(path).resolve(),
                                                     *Path(path).resolve().parents]
