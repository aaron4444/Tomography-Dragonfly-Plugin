"""Input fields built from the parameters in an operator's json."""
import os

from PyQt6 import QtCore, QtWidgets as W


class PathEdit(W.QWidget):
    def __init__(self, kind, value=''):
        super().__init__()
        self.kind = kind
        self.edit = W.QLineEdit(str(value))
        button = W.QToolButton(text='...')
        button.clicked.connect(self.browse)
        row = W.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.edit)
        row.addWidget(button)

    def browse(self):
        start = self.edit.text()
        if self.kind == 'directory':
            path = W.QFileDialog.getExistingDirectory(self, 'Choose folder', start)
        elif self.kind == 'save_file':
            path = W.QFileDialog.getSaveFileName(self, 'Save as', start)[0]
        else:
            path = W.QFileDialog.getOpenFileName(self, 'Choose file', start)[0]
        if path:
            self.edit.setText(os.path.normpath(path))


class ParameterForm(W.QWidget):
    def __init__(self, parameters):
        super().__init__()
        self.parameters = {p['name']: p for p in parameters}
        self.fields, self.labels = {}, {}
        form = W.QFormLayout(self)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for p in parameters:
            editor = self.fields[p['name']] = self._editor(p)
            label = self.labels[p['name']] = W.QLabel(p.get('label', p['name']))
            label.setWordWrap(True)
            label.setFixedWidth(130)
            getattr(editor, 'edit', editor).setMinimumWidth(40)   # fits a narrow dock
            tip = ('%s\n(%s)' % (p.get('description', ''), p['name'])).strip()
            label.setToolTip(tip)
            editor.setToolTip(tip)
            form.addRow(label, editor)
            self._watch(editor, p['name'])
        if not parameters:
            form.addRow(W.QLabel('This operator has no settings.'))

    def _editor(self, p):
        kind, value = p['type'], p.get('default')
        if kind == 'bool':
            editor = W.QCheckBox()
        elif kind == 'enumeration':
            editor = W.QComboBox()
            for option in p['options']:
                for text, data in option.items():
                    editor.addItem(text, data)
            editor.setSizeAdjustPolicy(
                W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            editor.setMinimumContentsLength(8)
        elif kind == 'int':
            editor = W.QSpinBox()
            editor.setRange(int(p.get('minimum', -2**31)), int(p.get('maximum', 2**31 - 1)))
        elif kind == 'double':
            editor = W.QDoubleSpinBox()
            editor.setDecimals(int(p.get('precision', 6)))
            editor.setRange(float(p.get('minimum', -1e12)), float(p.get('maximum', 1e12)))
            if 'step' in p:
                editor.setSingleStep(float(p['step']))
        elif kind in ('file', 'save_file', 'directory'):
            return PathEdit(kind, value or '')
        else:
            editor = W.QLineEdit()
            if kind == 'select_scalars':
                editor.setPlaceholderText('names, separated by commas (blank = default)')
        # The wheel should scroll the form, not change a value by accident.
        editor.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        editor.wheelEvent = lambda event: event.ignore()
        if value is not None:
            self._set(editor, value)
        return editor

    @staticmethod
    def _set(editor, value):
        if isinstance(editor, W.QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, W.QComboBox):
            index = editor.findData(value)
            editor.setCurrentIndex(index if index >= 0 else editor.findText(str(value)))
        elif isinstance(editor, W.QSpinBox):
            editor.setValue(int(value))
        elif isinstance(editor, W.QDoubleSpinBox):
            editor.setValue(float(value))
        elif isinstance(value, list):
            editor.setText(', '.join(value))
        else:
            getattr(editor, 'edit', editor).setText('' if value is None else str(value))

    def _get(self, name):
        editor = self.fields[name]
        if isinstance(editor, W.QCheckBox):
            return editor.isChecked()
        if isinstance(editor, W.QComboBox):
            return editor.currentData()
        if isinstance(editor, (W.QSpinBox, W.QDoubleSpinBox)):
            return editor.value()
        text = getattr(editor, 'edit', editor).text().strip()
        if self.parameters[name]['type'] == 'select_scalars':
            return [v.strip() for v in text.split(',') if v.strip()] or None
        return text

    def _watch(self, editor, name):
        signal = (editor.toggled if isinstance(editor, W.QCheckBox) else
                  editor.currentIndexChanged if isinstance(editor, W.QComboBox) else
                  editor.valueChanged if isinstance(editor, (W.QSpinBox, W.QDoubleSpinBox)) else
                  getattr(editor, 'edit', editor).textChanged)
        signal.connect(lambda *_: self._mark(name))

    def _mark(self, name):
        """Changed settings are bold."""
        p = self.parameters[name]
        font = self.labels[name].font()
        font.setBold('default' in p and self._get(name) != p['default'])
        self.labels[name].setFont(font)

    def values(self):
        return {name: self._get(name) for name in self.fields}

    def set_values(self, values):
        for name, value in values.items():
            if name in self.fields:
                self._set(self.fields[name], value)
