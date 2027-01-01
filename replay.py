"""Run a saved pipeline without Dragonfly and keep a record of it.

    python replay.py PIPELINE.json DATA.mrc --results FOLDER [--repo Tomviz-HXN-Functions] [--keep]

Same operators, worker and files as the panel. Pipelines with a Segment step or a second input need
the panel. FOLDER gets one folder for each step (settings, log, tables) and record.json: the
SHA-256 of the data, all settings, the code of each step and the time. Run it with any Python that
has NumPy, such as the one of the tomobar environment. --keep leaves the volumes there as .npy.
"""
import argparse
import hashlib
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = next(HERE.glob('HXNTomography_*'))


def module(name):
    """A module of the plugin, without the part that needs Dragonfly."""
    if 'hxn_plugin' not in sys.modules:
        package = types.ModuleType('hxn_plugin')
        package.__path__ = [str(PLUGIN)]
        sys.modules['hxn_plugin'] = package
    return importlib.import_module('hxn_plugin.' + name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def work(O, env, job, folder):
    """Start the worker as the panel does. Returns what it made."""
    data = folder / 'data'
    data.mkdir(parents=True)
    job.update(folder=str(data), cancel=str(folder / 'cancel'))
    (data / 'job.json').write_text(json.dumps(job), encoding='utf-8')
    with open(folder / 'log.txt', 'w', encoding='utf-8') as log:
        p = subprocess.Popen([str(Path(env) / 'python.exe'), '-W', 'ignore', str(PLUGIN / 'worker.py'),
                              str(data / 'job.json')], cwd=folder, env=O.clean_environment(env),
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding='utf-8', errors='replace')
        for line in p.stdout:
            print('  ' + line, end='', flush=True)
            log.write(line)
    if p.wait() or not (data / 'result.json').is_file():
        raise SystemExit('Stopped: see %s' % (folder / 'log.txt'))
    return json.loads((data / 'result.json').read_text(encoding='utf-8'))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('pipeline')
    a.add_argument('data')
    a.add_argument('--results', required=True)
    a.add_argument('--repo')
    a.add_argument('--keep', action='store_true')
    a = a.parse_args()
    O, P = module('operators'), module('pipeline')
    repo = a.repo or O.load_settings()['repo']
    operators = O.find_operators(repo)
    known = {o.key: o for o in operators}
    steps, _ = P.load(a.pipeline, operators)
    steps = [s for s in steps if not s.get('skip')]
    for s in steps:
        if 'segment' in s or known[s['operator']].ports[1:]:
            raise SystemExit('"%s" needs the panel in Dragonfly' % P.title(s))
    env, results = O.worker_environment(operators), Path(a.results).resolve()
    results.mkdir(parents=True, exist_ok=True)
    if (results / 'record.json').exists():
        raise SystemExit('%s already holds a run: choose another folder' % results)
    shutil.copy(a.pipeline, results / 'pipeline.json')
    source = Path(a.data).resolve()
    print('Reading %s' % source)
    record = {'data': source.name, 'data_sha256': sha256(source), 'data_bytes': source.stat().st_size,
              'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'windows': platform.version(), 'steps': []}

    def given(items):
        angles = items[0]['angles']
        return {'arrays': [{'name': i['name'], 'file': i['file']} for i in items],
                'spacing': items[0]['spacing'], 'angles': angles}
    first = work(O, env, {'action': 'load', 'path': str(source)}, results / '0_open')
    series = latest = given(first)
    geometry = {id(series): {}}
    for number, step in enumerate(steps, 1):
        operator = known[step['operator']]
        print('\nStep %d of %d: %s' % (number, len(steps), operator.label))
        used = latest if P.on_volume(operator) else series
        folder = results / ('%d_%s' % (number, operator.key))
        values = O.fill_run_files(operator, P.step_values(operator, step, geometry.get(id(used), {})), folder)
        extra, other = O.own_values(operator, repo, operators)
        values.update(extra)
        begin = time.time()
        made = work(O, env, {'action': 'run', 'operator': str(operator.path), 'parameters': values,
                             'inputs': {operator.ports[0]: used}, 'environment': other}, folder)
        entry = {'operator': operator.key, 'label': operator.label, 'parameters': values,
                 'code': O.fingerprint(operator), 'seconds': round(time.time() - begin)}
        (folder / 'settings.json').write_text(json.dumps(entry, indent=1), encoding='utf-8')
        if (folder / 'summary.json').is_file():
            entry['summary'] = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        record['steps'].append(entry)
        (results / 'record.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
        latest = given(made)
        before = geometry.get(id(used), {})
        if operator.superlattice:
            if operator.key in O.NEW_VOLUME:
                geometry[id(latest)], series = O.handed_on(folder), latest
            else:
                before.update(O.handed_on(folder))
        elif latest['angles']:
            geometry[id(latest)] = O.geometry_after(operator, values, folder, before, [])
            series = latest
    if not a.keep:
        for folder in results.glob('*/data'):
            shutil.rmtree(folder)
    record['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (results / 'record.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    print('\nRecord: %s' % (results / 'record.json'))


if __name__ == '__main__':
    main()
