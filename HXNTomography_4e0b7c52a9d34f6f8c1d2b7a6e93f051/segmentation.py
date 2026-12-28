"""Segmentation with Dragonfly's own functions: thresholds, islands, labels and watershed."""
import numpy as np
from ORSModel import createChannelFromNumpyArray
from ORSModel.ors import ROI, MultiROI
from OrsHelpers.processislandhelper import ProcessIslandHelper
from OrsHelpers.watershedhelper import WatershedHelper


def otsu(channel):
    return float(channel.getOtsu(0))


def threshold(channel, lower, upper, smallest=1):
    """ROI of the voxels from lower to upper, without pieces below `smallest` voxels."""
    if lower > upper:
        raise ValueError('The lower limit is above the upper limit.')
    roi = ROI()
    roi.copyShapeFromStructuredGrid(channel)
    roi.paintBoxIfInRange(channel.getBox(), 1, 0, lower, upper, channel)
    if smallest > 1 and not roi.getIsEmpty():
        ProcessIslandHelper.processIslands(roi, smallest, True, False, 0)
    if roi.getIsEmpty():
        roi.deleteObject()
        raise ValueError('No voxels are left with these settings.')
    return roi


def label(roi):
    """MultiROI with one label for every connected piece."""
    labels = MultiROI()
    labels.copyShapeFromStructuredGrid(roi)
    roi.getConnectedComponent(0, False, None, labels)
    return labels


def _seeds(mask, distance, image=None):
    """One seed per object, and the map it was found in: maxima at least `distance` apart of the
    depth inside the mask or, with an image, of its brightness."""
    from scipy import ndimage
    from skimage.feature import peak_local_max
    if image is None:
        height = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1, 1:-1]
        smooth = ndimage.gaussian_filter(height, 1)
    else:
        height = smooth = ndimage.gaussian_filter(np.nan_to_num(image.astype(np.float32)), 0.7)
        height = height - height[mask].min()
    height = np.where(mask, height, 0)
    # A piece without a maximum of its own would get no label, so look in every piece.
    pieces = ndimage.label(mask)[0]
    peaks = peak_local_max(smooth, min_distance=max(int(distance), 1), exclude_border=False,
                           labels=pieces if image is None else mask.astype(np.uint8))
    if image is not None:
        without = np.setdiff1d(np.arange(1, pieces.max() + 1), pieces[tuple(peaks.T)])
        if len(without):
            peaks = np.vstack([peaks, ndimage.maximum_position(smooth, pieces, without)]).astype(int)
    seeds = np.zeros(mask.shape, np.uint32)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return seeds, height


def separate(roi, distance, image=None):
    """MultiROI of touching objects, cut apart by Dragonfly's watershed: at the narrow places or,
    with an image (a channel), at the dark ones."""
    mask = np.array(roi.getNDArray()) > 0
    seeds, height = _seeds(mask, distance, None if image is None else np.array(image.getNDArray()))
    temporary = []

    def channel(array):
        c = createChannelFromNumpyArray(array)
        c.setAsTemporaryObject()
        c.setBox(roi.getBox())
        temporary.append(c)
        return c
    try:
        # The watershed follows the edge map: high where objects touch.
        edges = channel(((height.max() - height) / height.max() * 10000).astype(np.uint16))
        start = MultiROI()
        temporary.append(start)
        start.copyShapeFromStructuredGrid(roi)
        channel(seeds).getAsMultiROI(start, None)
        labels = MultiROI()
        labels.copyShapeFromStructuredGrid(roi)
        if not WatershedHelper.watershedFromALabeledMultiROI(edges, 0, start, labels, ROIMask=roi):
            labels.deleteObject()
            raise RuntimeError('Dragonfly\'s watershed failed.')
        return labels
    finally:
        for item in temporary:
            item.deleteObject()
