# HXN Tomography for Dragonfly

A plugin for Dragonfly 3D World that adds a panel with two tabs:

- **Reconstruct** runs the pre-processing (1.x), alignment (2.x) and reconstruction (3.x) operators of
  [Tomviz-HXN-Functions](https://github.com/aaron4444/Tomviz-HXN-Functions) on Dragonfly datasets:
  SART/SIRT + TV and RESIRE with a tilted axis, ToMoBAR, PFITRE, projection matching and more.
- **Segment** turns a volume into a ROI or MultiROI with Dragonfly's own functions.

The operators are not copied into this repository. The panel reads them from your
Tomviz-HXN-Functions folder and runs them in their own pixi environments, outside Dragonfly's Python.

## Needs

- Windows and Dragonfly 3D World 2025.1 (the only version tried).
- Tomviz-HXN-Functions, set up as its README says: the `tomobar` environment and
  `setup_operators.py`, which writes `local-operators`. Tomviz itself is not needed.
- An NVIDIA GPU for most reconstructions. The Segment tab needs none of this.

## Install

    powershell -ExecutionPolicy Bypass -File install.ps1 -Operators C:\path\to\Tomviz-HXN-Functions

Restart Dragonfly. The panel is under **Workflows > HXN Tomography**. **Operators...** in the panel
changes the folder. To remove the plugin, delete `HXNTomography_4e0b...` from
`%LOCALAPPDATA%\Comet\Dragonfly2025.1\pythonUserExtensions\Plugins`.

## Reconstruct

1. **Open EMD, HDF5 or TIFF** brings in every array with its angles and pixel size. Or choose a
   dataset that is already in Dragonfly and enter its angles: `-90:90` (evenly spaced), a list, or a
   file (`.txt`, `.npy`, or `.csv` with a column Theta, Angle or Tilt). Slices (Z) are the tilts.
2. Tick datasets under **Process along** to align them exactly like the chosen one.
3. Choose an operator and run it. Results are new datasets; the input is never changed.
   Their names list the steps: `Au_L 1.2b 2.2 2.3`.

A usual run: 1.2b Clean, 2.2 MLL Stage Scaling Fix (MLL data), 2.3 Pre-alignment, 2.9 Projection
Matching, 3.1 with "Accelerated SIRT". The axis file and transforms pass from step to step.

**Check "Rotation axis lies along".** HXN `.emd` stacks: Array X. TIFF stacks with a vertical axis:
Array Y. Dragonfly's X and Y are the operators' array X and Y.

Each run keeps its settings, log, axis file and transforms in
`Documents\Dragonfly Tomography` (**Results...** changes this). Keep those folders as long as you
work with the dataset: later steps read the axis file and transforms from there.

## Segment

1. Choose the volume. A new reconstruction is chosen for you.
2. Click **Otsu** for a threshold, or type limits. **Smallest piece** removes specks.
3. Create a ROI, a MultiROI with one label per connected piece, or a MultiROI in which touching
   objects are cut apart (watershed). **Separate at** "Narrow places" suits solid objects that touch.
   "Dark gaps" suits closely packed particles, one per bright spot, such as a nanoparticle lattice.
   If objects are cut into too many parts, raise **Object spacing**; if they stay joined, lower it.
   Check the result by eye: sizes depend on the threshold.

**Segmentation Wizard (AI)...** opens Dragonfly's own wizard with the chosen volume, for data that a
threshold can't separate. It may need its own Dragonfly license.

## Not included

- The interactive panels (such as the side-by-side comparison in 3.8). The operators run with the
  settings you enter.
- The segmentation (4.x) and other (5.x) operators of Tomviz-HXN-Functions.
- The Scan button of 2.2: enter the values of the stage fit yourself.
- Scan IDs: 1.6 to 1.8 match images by tilt angle.

## License

GPL-3.0, like Tomviz-HXN-Functions. Dragonfly is a product of Comet and is not part of this project.
