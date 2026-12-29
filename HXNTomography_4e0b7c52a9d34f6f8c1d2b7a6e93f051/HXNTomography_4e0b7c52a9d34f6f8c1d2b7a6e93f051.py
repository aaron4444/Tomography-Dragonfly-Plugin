"""HXN tomography for Dragonfly: alignment, rotation axis and reconstruction.

Runs the operators of Tomviz-HXN-Functions (the ones made for Tomviz) on Dragonfly datasets.
"""
__version__ = '1.2.0'

from ORSServiceClass.OrsPlugin.orsPlugin import OrsPlugin
from ORSServiceClass.OrsPlugin.uidescriptor import UIDescriptor
from ORSServiceClass.actionAndMenu.menu import Menu
from ORSServiceClass.decorators.infrastructure import menuItem


class HXNTomography_4e0b7c52a9d34f6f8c1d2b7a6e93f051(OrsPlugin):

    # Plugin definition
    multiple = False
    savable = False
    keepAlive = False
    canBeGenericallyOpened = True

    # UIs
    UIDescriptors = [UIDescriptor(name='MainForm',
                                  title='HXN Tomography',
                                  dock='right',
                                  tab='HXN Tomography',
                                  modal=False,
                                  collapsible=True,
                                  floatable=True)]

    def __init__(self, varname=None):
        super().__init__(varname)

    @classmethod
    def getMainFormClass(cls):
        from .mainform import MainForm
        return MainForm

    @classmethod
    @menuItem('Workflows')
    def openHXNTomography(cls):
        return Menu(title='HXN Tomography',
                    id_='HXNTomography01',
                    section='100_Reconstruction',
                    action=cls.getActionStringForStartupDefault(),
                    sortOrder='02')
