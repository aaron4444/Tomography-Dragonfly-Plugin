"""The "Pipeline" tab: collect steps, save them and run them one after the other."""
import copy
from pathlib import Path

from ORSModel import orsObj
from PyQt6 import QtCore, QtWidgets as W

from . import channels as C
from . import operators as O
from . import pipeline as P
from .parameterform import ParameterForm
from .segmentpage import segment

ROLE = QtCore.Qt.ItemDataRole.UserRole
CHECKED, UNCHECKED = QtCore.Qt.CheckState.Checked, QtCore.Qt.CheckState.Unchecked


class PipelinePage(W.QWidget):

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.current = None                              # the run in progress
        self.notes = ()                                  # about the loaded pipeline
        layout = W.QVBoxLayout(self)
        self.start_label = W.QLabel()
        self.start_label.setWordWrap(True)
        layout.addWidget(self.start_label)
        self.second = {}                                 # port: (row, chooser)
        for port in P.SECOND:
            row = W.QWidget()
            line = W.QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            box = main._channel_picker()
            box.setToolTip('As it was measured, not aligned.')
            line.addWidget(W.QLabel('%s dataset' % port.capitalize()))
            line.addWidget(box, 1)
            row.setVisible(False)
            layout.addWidget(row)
            self.second[port] = row, box
        self.presets = W.QPushButton('Presets')
        self.presets.setToolTip('Suggested steps for XRF, for phase, and for both together')
        menu = W.QMenu(self.presets)
        for name, path in P.presets():
            menu.addAction(name, lambda p=path: self.attempt(lambda: self.open(p)))
        self.presets.setMenu(menu)
        layout.addWidget(self.presets)
        self.list = W.QListWidget()
        self.list.setDragDropMode(W.QAbstractItemView.DragDropMode.InternalMove)
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setToolTip('Ticked steps run from top to bottom. Drag to change the order, '
                             'double-click to change settings.')
        self.list.itemDoubleClicked.connect(lambda _: self.attempt(self.edit))
        layout.addWidget(self.list, 2)
        self.list.itemChanged.connect(lambda _: self.show_second())
        self.editing = [self.presets]
        for buttons in (
                (('Take from dataset', 'The steps that made the dataset chosen under Reconstruct',
                  self.take),
                 ('Edit...', 'Change the settings of the selected step', self.edit),
                 ('Remove', 'Remove the selected step', self.remove)),
                (('Load...', 'Open a saved pipeline', self.load),
                 ('Save...', 'Save the steps and their settings', self.save),
                 ('Clear', 'Remove all steps', self.clear))):
            row = W.QHBoxLayout()
            for text, tip, action in buttons:
                button = W.QPushButton(text)
                button.setToolTip(tip)
                button.setMinimumWidth(40)
                button.clicked.connect(lambda _, a=action: self.attempt(a))
                row.addWidget(button)
                self.editing.append(button)
            layout.addLayout(row)
        row = W.QHBoxLayout()
        self.run_button = W.QPushButton('Run pipeline')
        self.run_button.clicked.connect(lambda: self.attempt(self.run))
        self.cancel_button = W.QPushButton('Cancel')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(main.cancel)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        self.message = W.QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        log = self.log = W.QPlainTextEdit(readOnly=True)
        log.setDocument(main.log.document())             # the same text as under Reconstruct
        log.textChanged.connect(lambda: log.verticalScrollBar().setValue(
            log.verticalScrollBar().maximum()))
        layout.addWidget(log, 1)

    def attempt(self, action):
        try:
            action()
        except (ValueError, OSError) as exc:
            self.message.setText(str(exc))

    # ------------------------------------------------------------ steps

    def steps(self):
        out = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            step = copy.deepcopy(item.data(ROLE))
            step.pop('skip', None)
            if item.checkState() != CHECKED:
                step['skip'] = True
            out.append(step)
        return out

    def operator(self, step):
        return next((o for o in self.main.operators if o.key == step.get('operator')), None)

    def _fill(self, item, step):
        item.setText(P.title(step))
        item.setToolTip(P.describe(step, self.operator(step)))
        item.setData(ROLE, step)

    def add(self, step):
        item = W.QListWidgetItem()
        self._fill(item, step)
        item.setFlags((item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                      & ~QtCore.Qt.ItemFlag.ItemIsDropEnabled)
        item.setCheckState(UNCHECKED if step.get('skip') else CHECKED)
        self.list.addItem(item)
        self.show_second()
        self.show_notes()

    def show_notes(self):
        self.message.setText('\n'.join(['%d steps' % self.list.count(),
                                        *P.warnings(self.steps()), *self.notes]))

    def show_second(self):
        """The chooser for a second dataset only when a ticked step needs one."""
        needed = P.second_inputs(self.steps(), self.main.operators)
        for port, (row, box) in self.second.items():
            if row.isHidden() == (port in needed):
                row.setVisible(port in needed)
                box.updateComboBox()

    def replace(self, steps, notes=()):
        self.list.clear()
        self.notes = tuple(notes)
        for step in steps:
            self.add(step)

    def clear(self):
        self.list.clear()
        self.notes = ()
        self.message.clear()
        self.show_second()

    def remove(self):
        if self.list.currentRow() >= 0:
            self.list.takeItem(self.list.currentRow())
            self.show_second()

    def edit(self):
        item = self.list.currentItem()
        if item is None or self.current is not None:
            return
        step = copy.deepcopy(item.data(ROLE))
        operator = self.operator(step)
        if operator is None:
            raise ValueError('Remove a segmentation step and add it again from the Segment tab.')
        form = ParameterForm(operator.parameters)
        form.set_values(step['parameters'])
        carried = [k for k in P.CARRIED if k in form.fields and k not in step['parameters']]
        for name in carried:
            form.fields[name].edit.setPlaceholderText('from the steps before')
        dialog = W.QDialog(self)
        dialog.setWindowTitle(operator.label)
        dialog.resize(480, 640)
        layout = W.QVBoxLayout(dialog)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(form)
        layout.addWidget(area)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok
                                     | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            step['parameters'] = {k: v for k, v in form.values().items()
                                  if not (k in carried and not v)}
            self._fill(item, step)
            self.show_notes()

    def take(self):
        channel = self.main.channel()
        done = C.get_steps(channel) if channel is not None else []
        if not done:
            raise ValueError('Under Reconstruct, choose a dataset that this panel made.')
        steps, notes = C.get_history(channel), []
        if steps is None:
            steps, folders = P.from_runs(channel.getTitle(), len(done),
                                         self.main.settings['results'], self.main.operators)
            notes = ['Settings read from the newest runs with these names:', *folders]
        for step in steps:
            operator = self.operator(step)
            if operator is None:
                raise ValueError('The operator %s is not in your operators folder.' % step['label'])
            P.check_operator(operator)
        self.replace(steps, notes)

    # ------------------------------------------------------------ files

    def _folder(self):
        folder = Path(self.main.settings['results']) / 'Pipelines'
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def save(self):
        if not self.list.count():
            raise ValueError('There are no steps to save.')
        path = W.QFileDialog.getSaveFileName(self, 'Save pipeline',
                                             str(self._folder() / 'pipeline.json'),
                                             'Pipelines (*.json)')[0]
        if path:
            P.save(path, self.steps())
            self.message.setText('Saved %s' % path)

    def load(self):
        path = W.QFileDialog.getOpenFileName(self, 'Load pipeline', str(self._folder()),
                                             'Pipelines (*.json)')[0]
        if path:
            self.open(path)

    def open(self, path):
        self.replace(*P.load(path, self.main.operators))

    # ------------------------------------------------------------ running

    def show_start(self):
        channel = self.main.channel()
        along = [c.getTitle() for c in map(orsObj, self.main.ticked()) if c is not None]
        self.start_label.setText(
            'Choose a dataset under Reconstruct.' if channel is None else
            'Starts from "%s"%s (chosen under Reconstruct)' % (
                channel.getTitle(), ' along with ' + ', '.join(along) if along else ''))

    def run(self):
        main = self.main
        if self.current is not None or main.process is not None:
            raise ValueError('Something is still running.')
        channel = main.channel()
        if channel is None:
            raise ValueError('Choose a dataset under Reconstruct first.')
        rows = [i for i in range(self.list.count()) if self.list.item(i).checkState() == CHECKED]
        if not rows:
            raise ValueError('There are no ticked steps. Add them with "Add to pipeline" in the '
                             'other tabs.')
        steps = [copy.deepcopy(self.list.item(i).data(ROLE)) for i in rows]
        for step in steps:
            if 'segment' not in step and self.operator(step) is None:
                raise ValueError('The operator %s is not in your operators folder.' % step['label'])
        if not main.apply_angles():
            return
        angles = C.get_angles(channel) is not None
        for step in steps:                               # before hours of work, not after
            operator = self.operator(step)
            if operator is None:
                if angles:
                    raise ValueError('Segmentation needs a volume: put a reconstruction before it.')
            elif operator.label[0] == '3':
                if C.get_angles(channel) is None:
                    raise ValueError('Reconstruction needs tilt angles. Enter them under '
                                     'Reconstruct.')
                angles = False
        second = {}
        for port in P.second_inputs(steps, main.operators):
            other = self.second[port][1].getSelectedObject()
            if other is None or other.getGUID() == channel.getGUID():
                raise ValueError('Choose the %s dataset above the list. The dataset under '
                                 'Reconstruct is the element map.' % port)
            second[port] = other.getGUID()
        start = [channel.getGUID(), *main.ticked()]
        self.current = {'steps': steps, 'next': 0, 'series': start, 'latest': start,
                        'second': second}
        self.list.setCurrentRow(-1)                      # Dragonfly's style hides its tick when off
        self.set_running(True)
        self.advance()

    def set_running(self, running):
        for widget in (self.list, self.run_button, *self.editing,
                       *(row for row, _ in self.second.values())):
            widget.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.main.set_busy(running)

    def advance(self):
        """Start the next step. The main form calls step_done when it has ended."""
        run = self.current
        if run is None:
            return
        if run['next'] == len(run['steps']):
            return self.stop('Finished all %d steps.' % len(run['steps']))
        step = run['steps'][run['next']]
        self.message.setText('Step %d of %d: %s' % (run['next'] + 1, len(run['steps']),
                                                    P.title(step)))
        try:
            operator = self.operator(step)
            volume = operator is None or P.on_volume(operator)
            data = [orsObj(guid) for guid in run['latest' if volume else 'series']]
            extra = {port: orsObj(run['second'][port])
                     for port in (operator.ports[1:] if operator else ())}
            if None in data or None in extra.values():
                raise ValueError('A dataset that this step needs was deleted.')
            if operator is None:
                W.QApplication.processEvents(
                    QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                self.main.write(segment(data[0], step['segment']) + '\n')
                self.step_done([])
            else:
                values = P.step_values(operator, step, C.get_geometry(data[0]))
                self.main.launch(data[0], data[1:], operator, values, extra)
        except Exception as exc:                         # shown here, and the run ends
            self.fail(str(exc) or repr(exc))

    def step_done(self, made):
        """made: the datasets of the step, first the active one."""
        run = self.current
        if run is None:
            return
        if made:
            run['latest'] = [c.getGUID() for c in made]
            operator = self.operator(run['steps'][run['next']])
            if C.get_angles(made[0]) is not None or (operator and operator.key in O.NEW_VOLUME):
                run['series'] = run['latest']
        run['next'] += 1
        QtCore.QTimer.singleShot(0, self.advance)        # after the finished step has cleaned up

    def fail(self, reason):
        run = self.current
        if run is not None:
            self.stop('Stopped at step %d of %d, %s: %s\nThe datasets of the earlier steps are '
                      'kept. To go on from there, untick the finished steps and run again.'
                      % (run['next'] + 1, len(run['steps']), P.title(run['steps'][run['next']]),
                         reason))

    def stop(self, text):
        self.current = None
        self.set_running(False)
        self.message.setText(text)
