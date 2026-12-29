"""The "Segment" tab: from a volume to a ROI or MultiROI with Dragonfly's own functions."""
from ORSModel.ors import Channel
from PyQt6 import QtCore, QtWidgets as W


def segment(channel, settings):
    """Make and publish what the settings (see pipeline.SEGMENT_DEFAULTS) ask for."""
    from . import segmentation as G
    lower, upper = settings['lower'], settings['upper']
    if lower == 'otsu':
        lower = G.otsu(channel)
    roi = G.threshold(channel, channel.getMinimumValue() if lower is None else lower,
                      channel.getMaximumValue() if upper is None else upper, settings['smallest'])
    if settings['make'] == 'roi':
        return 'Created "%s"' % _publish(roi, channel.getTitle() + ' - ROI')
    try:
        labels = (G.label(roi) if settings['make'] == 'pieces' else
                  G.separate(roi, settings['distance'], channel if settings['dark_gaps'] else None))
    finally:
        roi.deleteObject()
    labels.assignDefaultColors()
    title = _publish(labels, '%s - %s' % (channel.getTitle(), settings['make']))
    return 'Created "%s" with %d objects' % (title, labels.getLabelCount())


def _publish(item, title):
    item.setTitle(title)
    item.publish()
    return title


class SegmentPage(W.QWidget):

    def __init__(self, channel_box):
        super().__init__()
        self.add_to_pipeline = None                      # set by the main form
        self.otsu_text = None
        self.channel_box = channel_box
        layout = W.QVBoxLayout(self)
        form = W.QFormLayout()
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        form.addRow('Volume', channel_box)
        self.lower, self.upper = W.QLineEdit(), W.QLineEdit()
        for edit in (self.lower, self.upper):
            edit.setPlaceholderText('blank = no limit')
        otsu = W.QPushButton('Otsu')
        otsu.setToolTip('Lower limit that best splits the volume into dark and bright.')
        otsu.clicked.connect(self.use_otsu)
        row = W.QHBoxLayout()
        row.addWidget(self.lower)
        row.addWidget(otsu)
        form.addRow('From', row)
        form.addRow('To', self.upper)
        self.smallest = W.QSpinBox()
        self.smallest.setRange(1, 1_000_000_000)
        self.smallest.setValue(20)
        self.smallest.setSuffix(' voxels')
        self.smallest.setToolTip('Smaller connected pieces are removed.')
        form.addRow('Smallest piece', self.smallest)
        self.distance = W.QSpinBox()
        self.distance.setRange(1, 1000)
        self.distance.setValue(5)
        self.distance.setSuffix(' voxels')
        self.distance.setToolTip('For separating: least distance between the centers of two objects. '
                                 'Smaller values cut more. For a lattice: less than half its '
                                 'spacing.')
        form.addRow('Object spacing', self.distance)
        self.method = W.QComboBox()
        self.method.addItems(['Narrow places', 'Dark gaps'])
        self.method.setToolTip('Narrow places: for solid objects that touch.\n'
                               'Dark gaps: one object per bright spot, for closely packed particles.')
        self.method.currentIndexChanged.connect(lambda i: self.distance.setValue((5, 2)[i]))
        form.addRow('Separate at', self.method)
        for text, tip, action in (
                ('Create ROI', 'Everything between the limits', lambda: self.make('roi')),
                ('Label connected pieces', 'MultiROI with one label per connected piece',
                 lambda: self.make('pieces')),
                ('Separate touching objects', 'MultiROI from a watershed',
                 lambda: self.make('separated')),
                ('Segmentation Wizard (AI)...', 'Dragonfly\'s own tool: paint examples and train',
                 self.open_wizard)):
            button = W.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _, a=action: self.attempt(a))
            layout.addWidget(button)
        add = W.QPushButton('Add to pipeline')
        add.setToolTip('Adds one of these with the settings above as the next pipeline step. '
                       'An Otsu limit is worked out again for each volume.')
        menu = W.QMenu(add)
        for text, make in (('Create ROI', 'roi'), ('Label connected pieces', 'pieces'),
                           ('Separate touching objects', 'separated')):
            menu.addAction(text).triggered.connect(lambda _, m=make: self.attempt(
                lambda: self.add_to_pipeline(self.settings(m))))
        add.setMenu(menu)
        layout.addWidget(add)
        self.message = W.QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        layout.addStretch()
        channel_box.currentObjectChanged.connect(lambda *_: self.clear())

    def clear(self):
        self.lower.clear()
        self.upper.clear()
        self.message.clear()

    def choose(self, channel):
        self.channel_box.updateComboBox()
        self.channel_box.selectObject(channel)

    def channel(self) -> Channel:
        channel = self.channel_box.getSelectedObject()
        if channel is None:
            raise ValueError('Choose a volume first.')
        return channel

    def attempt(self, action):
        W.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.message.setText(action() or '')
        except Exception as exc:                         # shown here: a dialog adds nothing
            self.message.setText(str(exc) or repr(exc))
        finally:
            W.QApplication.restoreOverrideCursor()

    def use_otsu(self):
        def work():
            from . import segmentation as G
            self.otsu_text = '%.6g' % G.otsu(self.channel())
            self.lower.setText(self.otsu_text)
            self.upper.clear()
        self.attempt(work)

    @staticmethod
    def _limit(edit):
        text = edit.text().strip()
        try:
            return float(text) if text else None
        except ValueError:
            raise ValueError('Not a number: %s' % text) from None

    def settings(self, make):
        lower, upper = self._limit(self.lower), self._limit(self.upper)
        if lower is None and upper is None:
            raise ValueError('Enter a limit, or click Otsu.')
        if self.lower.text() == self.otsu_text:
            lower = 'otsu'
        return {'make': make, 'lower': lower, 'upper': upper, 'smallest': self.smallest.value(),
                'distance': self.distance.value(), 'dark_gaps': self.method.currentIndex() == 1}

    def make(self, make):
        return segment(self.channel(), self.settings(make))

    def open_wizard(self):
        name = 'OrsSegmentationWizard_9d380f1a93c611e9ac0ec86000a21918'
        module = __import__('OrsPythonPlugins.%s.%s' % (name, name), fromlist=[name])
        channel = self.channel()
        # After this click has ended: the wizard changes Dragonfly's whole layout.
        QtCore.QTimer.singleShot(0, lambda: getattr(module, name).startupFromChannels([channel]))
