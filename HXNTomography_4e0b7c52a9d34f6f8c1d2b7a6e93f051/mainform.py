"""The panel."""
import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from ORSModel import orsObj
from ORSModel.ors import Channel
from ORSServiceClass.ORSWidget.orsobjectclasscombobox.orsobjectclasscombobox import \
    OrsObjectClassComboBox
from ORSServiceClass.windowclasses.orsabstractwindow import OrsAbstractWindow
from OrsHelpers.datasethelper import DatasetHelper
from OrsLibraries.workingcontext import WorkingContext
from PyQt6 import QtCore, QtWidgets as W

from . import channels as C
from . import operators as O
from . import pipeline as P
from .parameterform import ParameterForm
from .pipelinepage import PipelinePage
from .segmentpage import SegmentPage

PLUGIN = 'HXNTomography_4e0b7c52a9d34f6f8c1d2b7a6e93f051'
GEOMETRY = ('rotation_axis', *P.CARRIED)


class MainForm(OrsAbstractWindow):

    def __init__(self, implementation, parent=None):
        super().__init__(implementation, parent)
        self.settings = O.load_settings()
        self.operators, self.saved_values = [], {}
        self.operator = self.form = self.process = self.job = None
        self.extra_inputs = {}
        self._build()
        WorkingContext.registerOrsWidget(PLUGIN, implementation, 'MainForm', self)
        self.load_operators()
        self.channel_changed()

    # ------------------------------------------------------------ layout

    def _build(self):
        self.tabs = W.QTabWidget()
        W.QVBoxLayout(self).addWidget(self.tabs)
        page = W.QWidget()
        self.tabs.addTab(page, 'Reconstruct')
        self.segment = SegmentPage(self._channel_picker())
        self.tabs.addTab(self.segment, 'Segment')
        self.segment.add_to_pipeline = self.add_segment_step
        layout = W.QVBoxLayout(page)

        box = W.QGroupBox('Data')
        self.data_form = W.QFormLayout(box)
        self.data_form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.open_button = W.QPushButton('Open EMD, HDF5 or TIFF...')
        self.open_button.setToolTip('Brings in every array with its tilt angles and pixel size.')
        self.open_button.clicked.connect(self.open_file)
        self.data_form.addRow(self.open_button)
        self.channel_box = self._channel_picker()
        self.channel_box.currentObjectChanged.connect(lambda *_: self.channel_changed())
        self.data_form.addRow('Dataset', self.channel_box)
        self.angle_edit = W.QLineEdit()
        self.angle_edit.setToolTip('One angle per slice: first:last (evenly spaced), a list, or a '
                                   'text, .csv or .npy file.')
        browse = W.QToolButton(text='...')
        browse.clicked.connect(self.browse_angles)
        self.angle_edit.returnPressed.connect(self.apply_angles)
        row = W.QHBoxLayout()
        row.addWidget(self.angle_edit)
        row.addWidget(browse)
        self.data_form.addRow('Tilt angles', row)
        self.along = W.QListWidget()
        self.along.setMaximumHeight(90)
        self.along.setToolTip('Alignment moves the ticked datasets exactly like the one above. '
                              'Fusion uses them as its elements.')
        self.along_label = W.QLabel('Process along')
        self.data_form.addRow(self.along_label, self.along)
        layout.addWidget(box)

        self.operator_box = W.QComboBox()
        self.operator_box.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.operator_box.currentIndexChanged.connect(self.operator_changed)
        layout.addWidget(self.operator_box)
        self.description = W.QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.scroll = W.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.scroll, 3)

        row = W.QHBoxLayout()
        self.run_button = W.QPushButton('Run')
        self.run_button.clicked.connect(self.run)
        self.cancel_button = W.QPushButton('Cancel')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        defaults = W.QPushButton('Defaults')
        defaults.clicked.connect(self.reset)
        for button in (self.run_button, self.cancel_button, defaults):
            row.addWidget(button)
        layout.addLayout(row)
        add = W.QPushButton('Add to pipeline')
        add.setToolTip('Adds this operator with these settings as the next step in the Pipeline tab.')
        add.clicked.connect(self.add_step)
        layout.addWidget(add)
        self.log = W.QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(5000)
        layout.addWidget(self.log, 1)

        row = W.QHBoxLayout()
        for text, name in (('Operators...', 'repo'), ('Results...', 'results')):
            button = W.QPushButton(text)
            button.clicked.connect(lambda _, n=name: self.choose_folder(n))
            row.addWidget(button)
        layout.addLayout(row)
        self.pipeline = PipelinePage(self)
        self.tabs.addTab(self.pipeline, 'Pipeline')
        self.tabs.currentChanged.connect(lambda _: self.pipeline.show_start())

    def _channel_picker(self):
        box = OrsObjectClassComboBox(self)
        box.setManagedClass([Channel])
        box.setImplementation(self.getImplementation())
        return box

    def write(self, text):
        self.log.moveCursor(self.log.textCursor().MoveOperation.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(self.log.textCursor().MoveOperation.End)

    def complain(self, text):
        self.write(text.rstrip() + '\n')
        W.QMessageBox.warning(self, 'HXN Tomography', text)

    # ------------------------------------------------------------ operators

    def load_operators(self):
        try:
            self.operators = O.find_operators(self.settings['repo'])
        except (ValueError, OSError) as exc:
            self.operators = []
            self.write('%s\n' % exc)
        self.operator_box.blockSignals(True)
        self.operator_box.clear()
        for operator in self.operators:
            self.operator_box.addItem(operator.label)
        keys = [o.key for o in self.operators]
        self.operator_box.setCurrentIndex(keys.index(O.FIRST) if O.FIRST in keys else 0)
        self.operator_box.blockSignals(False)
        self.operator_changed()

    def operator_changed(self, *_):
        if self.operator is not None and self.form is not None:
            self.saved_values[self.operator.key] = self.form.values()
        index = self.operator_box.currentIndex()
        self.operator = self.operators[index] if 0 <= index < len(self.operators) else None
        self.run_button.setEnabled(self.operator is not None and self.process is None
                                   and self.pipeline.current is None)
        for box in self.extra_inputs.values():
            self.data_form.removeRow(box)
        self.extra_inputs = {}
        if self.operator is None:
            return
        self.description.setText(self.operator.spec.get('description', ''))
        for port in self.operator.ports[1:]:
            box = self.extra_inputs[port] = self._channel_picker()
            self.data_form.addRow('Input: ' + port, box)
            box.updateComboBox()
        self.form = ParameterForm(self.operator.parameters)
        self.form.set_values(self.saved_values.get(self.operator.key, {}))
        self.scroll.setWidget(self.form)
        self.fill_geometry()

    def reset(self):
        if self.operator is not None:
            self.saved_values.pop(self.operator.key, None)
            self.form.set_values({p['name']: p.get('default') for p in self.operator.parameters})
            self.fill_geometry()

    def choose_folder(self, name):
        path = W.QFileDialog.getExistingDirectory(
            self, 'Tomviz-HXN-Functions folder' if name == 'repo' else 'Folder for results',
            self.settings[name])
        if path:
            self.settings[name] = str(Path(path))
            O.save_settings(self.settings)
            if name == 'repo':
                self.load_operators()

    # ------------------------------------------------------------ pipeline

    def add_step(self):
        if self.operator is None or self.pipeline.current is not None:
            return
        channel = self.channel()
        geometry = C.get_geometry(channel) if channel is not None else {}
        try:
            self.pipeline.add(P.operator_step(self.operator, self.form.values(), geometry))
        except ValueError as exc:
            return self.complain(str(exc))
        self.write('Added to the pipeline: %s\n' % self.pipeline.message.text())

    def add_segment_step(self, settings):
        if self.pipeline.current is not None:
            raise ValueError('The pipeline is running.')
        self.pipeline.add({'segment': settings})
        return 'Added to the pipeline: ' + self.pipeline.message.text()

    # ------------------------------------------------------------ data

    def channel(self):
        return self.channel_box.getSelectedObject()

    def channel_changed(self):
        channel = self.channel()
        self.angle_edit.clear()
        self.angle_edit.setPlaceholderText('first:last, a list, or a file')
        if channel is not None:
            angles = C.get_angles(channel)
            if angles:
                self.angle_edit.setPlaceholderText(O.describe_angles(angles))
        self.list_channels()
        self.fill_geometry()

    def list_channels(self):
        """Datasets of the same size, which can be processed together with the chosen one."""
        channel, ticked = self.channel(), self.ticked()
        self.along.clear()
        if channel is not None:
            for other in Channel.getAllRepresentableInstances():
                if (other.getGUID() != channel.getGUID()
                        and C.shape_of(other) == C.shape_of(channel)
                        and other.getIsAvailableInContext(self.getImplementation())):
                    item = W.QListWidgetItem(other.getTitle(), self.along)
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, other.getGUID())
                    item.setCheckState(QtCore.Qt.CheckState.Checked if other.getGUID() in ticked
                                       else QtCore.Qt.CheckState.Unchecked)
        self.along.setVisible(self.along.count() > 0)
        self.along_label.setVisible(self.along.count() > 0)

    def ticked(self):
        items = [self.along.item(i) for i in range(self.along.count())]
        return [item.data(QtCore.Qt.ItemDataRole.UserRole) for item in items
                if item.checkState() == QtCore.Qt.CheckState.Checked]

    def fill_geometry(self):
        """Axis direction, axis file and transforms that earlier steps found for this dataset."""
        channel = self.channel()
        if channel is None or self.form is None:
            return
        found = C.get_geometry(channel)
        values = {k: found.get(k, '') for k in GEOMETRY if k != 'rotation_axis'}
        if 'rotation_axis' in found:
            values['rotation_axis'] = found['rotation_axis']
        self.form.set_values(values)

    def browse_angles(self):
        path = W.QFileDialog.getOpenFileName(self, 'Tilt angles', '',
                                             'Angles (*.txt *.csv *.tsv *.tlt *.rawtlt *.npy);;All files (*)')[0]
        if path:
            self.angle_edit.setText(path)
            self.apply_angles()

    def apply_angles(self):
        """Store what was typed with the dataset. True unless it was wrong."""
        channel, text = self.channel(), self.angle_edit.text()
        if channel is None or not text.strip():
            return True
        try:
            angles = O.parse_angles(text, channel.getZSize())
        except (ValueError, OSError, IndexError) as exc:
            self.complain(str(exc))
            return False
        C.set_angles(channel, angles)
        self.angle_edit.clear()
        self.angle_edit.setPlaceholderText(O.describe_angles(angles))
        return True

    # ------------------------------------------------------------ running

    def new_folder(self, name):
        root = Path(self.settings['results'])
        folder = root / ('%s_%s' % (time.strftime('%Y%m%d_%H%M%S'), name))
        n = 2
        while folder.exists():
            folder = root / ('%s_%s_%d' % (time.strftime('%Y%m%d_%H%M%S'), name, n))
            n += 1
        (folder / 'data').mkdir(parents=True)
        return folder

    def open_file(self):
        path = W.QFileDialog.getOpenFileName(
            self, 'Open', '', 'Tomography (*.emd *.h5 *.hdf5 *.tif *.tiff *.mrc *.rec *.map);;All files (*)')[0]
        if path:
            try:
                self.start({'action': 'load', 'path': path}, self.new_folder('open'))
            except (ValueError, OSError) as exc:
                self.complain(str(exc))

    def run(self):
        try:
            channel = self.channel()
            if channel is None:
                raise ValueError('Choose a dataset first.')
            if not self.apply_angles():
                return
            along = [other for other in map(orsObj, self.ticked()) if other is not None]
            extra = {port: box.getSelectedObject() for port, box in self.extra_inputs.items()}
            self.launch(channel, along, self.operator, self.form.values(), extra)
        except (ValueError, OSError) as exc:
            self.complain(str(exc))

    def launch(self, channel, along, operator, form_values, extra=None):
        """Run an operator on a channel and those along with it. Raises if it can't start."""
        angles = C.get_angles(channel)
        kinds = {p['name']: p['type'] for p in operator.spec.get('inputs') or []}
        if angles is None and (kinds.get('volume') == 'TiltSeries' or operator.label[0] == '3'):
            raise ValueError('This operator needs tilt angles. Enter first:last, such as '
                             '-90:90, or choose a file.')
        for port, other in (extra or {}).items():
            if other is None:
                raise ValueError('Choose a dataset for the input "%s".' % port)
        before, history = C.get_geometry(channel), C.get_history(channel)
        if history is not None:
            # Without the check of P.operator_step: a step with two inputs is history, too.
            history = history + [{'operator': operator.key, 'label': operator.label, 'parameters': {
                k: v for k, v in form_values.items()
                if not (k in P.CARRIED and v == before.get(k, ''))}}]
        folder = self.new_folder(operator.key)
        try:
            values = O.fill_run_files(operator, form_values, folder)
            extra_values, environment = O.own_values(operator, self.settings['repo'], self.operators)
            values.update(extra_values)
            inputs = {operator.ports[0]: C.export([channel, *along], folder / 'data',
                                                  operator.ports[0], angles)}
            for port, other in (extra or {}).items():
                inputs[port] = C.export([other], folder / 'data', port, C.get_angles(other))
            (folder / 'settings.json').write_text(json.dumps(
                {'operator': operator.label, 'dataset': channel.getTitle(), 'parameters': values,
                 'code': O.fingerprint(operator)},
                indent=1), encoding='utf-8')
            self.start({'action': 'run', 'operator': str(operator.path), 'parameters': values,
                        'inputs': inputs, 'environment': environment}, folder, operator=operator,
                       values=values, before=before, source=channel.getGUID(),
                       steps=C.get_steps(channel) + [operator.label.split()[0]], history=history)
        except (ValueError, OSError):
            if self.process is None:
                shutil.rmtree(folder, ignore_errors=True)
            raise

    def start(self, job, folder, **context):
        env = O.worker_environment(self.operators)
        job.update(folder=str(folder / 'data'), cancel=str(folder / 'cancel'))
        path = folder / 'data' / 'job.json'
        path.write_text(json.dumps(job), encoding='utf-8')
        self.job = dict(context, action=job['action'], folder=folder)
        self.log.clear()
        name = context['operator'].label if 'operator' in context else 'Opening ' + job['path']
        self.write(name + '\n')
        process = self.process = QtCore.QProcess(self)
        variables = QtCore.QProcessEnvironment()
        for key, value in O.clean_environment(env).items():
            variables.insert(key, value)
        process.setProcessEnvironment(variables)
        process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        process.setStandardInputFile(QtCore.QProcess.nullDevice())
        process.setWorkingDirectory(str(folder))
        process.readyReadStandardOutput.connect(self.read_output)
        process.finished.connect(self.finished)
        process.errorOccurred.connect(self.failed_to_start)
        self.set_busy(True)
        process.start(str(Path(env) / 'python.exe'),
                      ['-W', 'ignore', str(Path(__file__).with_name('worker.py')), str(path)])

    def set_busy(self, busy):
        busy = busy or self.pipeline.current is not None  # also between two steps
        self.pipeline.run_button.setEnabled(not busy)
        self.run_button.setEnabled(not busy and self.operator is not None)
        self.open_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        for button in (self.cancel_button, self.pipeline.cancel_button):
            button.setText('Cancel')

    def read_output(self):
        if self.process is not None:
            self.write(bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace')
                       .replace('\r\n', '\n'))

    def cancel(self):
        """First click: the operator stops at its next check. Second click: end the process."""
        if self.process is None:
            return
        if self.cancel_button.text() == 'Cancel':
            (self.job['folder'] / 'cancel').touch()
            for button in (self.cancel_button, self.pipeline.cancel_button):
                button.setText('Stop now')
            self.write('Canceling...\n')
        else:
            self.kill()

    def kill(self):
        """The worker has started another process, so end the whole tree."""
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(int(self.process.processId()))],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)

    def failed_to_start(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.write('Could not start Python: %s\n' % self.process.errorString())
            self.process = None
            self.set_busy(False)
            self.pipeline.fail('Python did not start.')

    def finished(self, code, _status):
        self.read_output()
        job, self.process = self.job, None
        self.set_busy(False)
        folder, stopped = job['folder'], (job['folder'] / 'cancel').exists()
        made = None
        try:
            result = folder / 'data' / 'result.json'
            if code == 0 and result.is_file():
                made = self.import_result(job, json.loads(result.read_text(encoding='utf-8')))
            elif not stopped:
                self.write('Failed.\n')
        except Exception:                                # e.g. out of memory: say it in the panel
            self.write(traceback.format_exc())
        finally:
            (folder / 'log.txt').write_text(self.log.toPlainText(), encoding='utf-8')
            shutil.rmtree(folder / 'data', ignore_errors=True)
            if job['action'] == 'load':
                shutil.rmtree(folder, ignore_errors=True)
        if made and not stopped:
            self.pipeline.step_done(made)
        else:
            self.pipeline.fail('canceled.' if stopped else 'see the messages below.')

    def import_result(self, job, items):
        made = []
        for item in items:
            if job['action'] == 'load':
                title = item['name']
            else:
                title = ' '.join([item['name'], *job['steps']])       # such as Au_L 2.3 2.9 3.1
                if item['port'] != 'volume':
                    title += ' (%s)' % item['port']
            channel = C.create(item, title)
            superlattice = job['action'] == 'run' and job['operator'].superlattice
            if superlattice and job['operator'].key in O.NEW_VOLUME:
                C.set_geometry(channel, dict(O.handed_on(job['folder']), shape=list(C.shape_of(channel))))
            if job['action'] == 'run' and item['angles']:
                C.set_geometry(channel, O.geometry_after(
                    job['operator'], job['values'], job['folder'], job['before'],
                    C.shape_of(channel)))
            if job['action'] == 'run':
                C.set_steps(channel, job['steps'])
                if job['history'] is not None:
                    C.set_history(channel, job['history'])
            DatasetHelper.setDerivedNew(channel)
            channel.publish()
            made.append(channel)
            if job['action'] == 'run' and not item['angles']:
                self.segment.choose(channel)             # a volume: ready to segment
            self.write('Created "%s"\n' % title)
        new_volume = job['action'] == 'run' and job['operator'].key in O.NEW_VOLUME
        if job['action'] == 'run' and job['operator'].superlattice and not new_volume:
            source = orsObj(job['source'])                # the next step finds the sites with its volume
            if source is not None:
                C.set_geometry(source, dict(C.get_geometry(source), **O.handed_on(job['folder']),
                                            shape=list(C.shape_of(source))))
        if made and (made[0].getUserInfo(C.ANGLES) or job['action'] == 'load' or new_volume):
            self.channel_box.updateComboBox()            # go on with the new tilt series
            self.channel_box.selectObject(made[0])
        self.channel_changed()
        if made and made[0].getUserInfo(C.ANGLES):
            # The next step goes on with the datasets made together here, not with older ones.
            along = [channel.getGUID() for channel in made[1:]] if job['action'] == 'run' else []
            for i in range(self.along.count()):
                item = self.along.item(i)
                ticked = item.data(QtCore.Qt.ItemDataRole.UserRole) in along
                item.setCheckState(QtCore.Qt.CheckState.Checked if ticked
                                   else QtCore.Qt.CheckState.Unchecked)
                if ticked:
                    self.along.scrollToItem(item)
        return made

    def cleanup(self):
        self.pipeline.current = None
        if self.process is not None:
            process = self.process
            process.finished.disconnect()
            process.readyReadStandardOutput.disconnect()
            process.errorOccurred.disconnect()
            (self.job['folder'] / 'cancel').touch()
            if not process.waitForFinished(3000):
                self.kill()
                process.waitForFinished(3000)
            shutil.rmtree(self.job['folder'] / 'data', ignore_errors=True)
            self.process = None
        for box in (self.channel_box, self.segment.channel_box, *self.extra_inputs.values(),
                    *(box for _, box in self.pipeline.second.values())):
            box.cleanup()
        super().cleanup()
