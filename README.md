# HXN Tomography for Dragonfly

A plugin for Dragonfly 3D World that adds a panel with three tabs:

- **Reconstruct** runs the pre-processing (1.x), alignment (2.x) and reconstruction (3.x) operators of
  [Tomviz-HXN-Functions](https://github.com/aaron4444/Tomviz-HXN-Functions) on Dragonfly datasets:
  SART/SIRT + TV and RESIRE with a tilted axis, ToMoBAR, PFITRE, projection matching and more.
- **Segment** turns a volume into a ROI or MultiROI with Dragonfly's own functions.
- **Pipeline** chains steps of both, saves them as a file and runs them in one go.

These operators are not copied into this repository. The panel reads them from your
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

1. **Open EMD, HDF5 or TIFF** (also MRC) brings in every array with its angles and pixel size. Or choose a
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

**3.10 Direct Fourier (DFM)** comes with this plugin (`own_operators`). It is the Direct Fourier
Reconstruction of Tomviz, with the same result, but it also takes the axis position and tilt that
the steps before it found. It needs no GPU and takes seconds. Gaps between tilts stay empty, so noise
and streaks are stronger than with 3.1, and values can be negative. It does not use the mask of
areas that were outside the image before alignment.

**1.0 Match XRF and Phase** also comes with this plugin. It uses the matching of 1.7 from your
Tomviz-HXN-Functions folder.

## Pipeline

1. Collect the steps: set up an operator and click **Add to pipeline** (nothing has to run yet), or
   choose a finished dataset under Reconstruct and click **Take from dataset** in the Pipeline tab.
   The Segment tab has its own **Add to pipeline**.
2. Drag steps to change their order, untick those to skip, double-click to change settings.
3. **Save** writes a `.json` file that also works for other datasets and on other computers.
4. Choose the dataset, and tick others to process along, under Reconstruct. Then **Run pipeline**.

- The axis file and transforms are not stored: each step gets those that the steps before it found.
  A file you chose yourself is stored with its full path.
- Several reconstructions in a row all start from the last aligned tilt series, to compare them.
  Segmentation goes on with the newest volume, only the chosen dataset, not those along with it.
- A limit that came from **Otsu** is worked out again for each volume. A typed limit stays.
- If a step fails, the run stops and the finished datasets stay. Fix the step, untick the finished
  ones and run again.
- **Check the settings that belong to one scan** before you use a pipeline on another, such as the
  angle offset and scaling of 2.2.
- Operators that need a second dataset (1.6, 1.7, 1.8, 3.9b) can't be part of a pipeline. The
  exception is 1.0, which takes the phase chosen in the Pipeline tab.

### Presets

**Presets** in the Pipeline tab fills the list with suggested steps. Change them as you like and save
your own version.

| Preset | Steps |
|---|---|
| XRF | 1.2b Clean, 2.2 MLL fix (off), 2.3 Pre-alignment, 2.9 Projection Matching, 3.1 Accelerated SIRT, ROI (off) |
| Phase only | 1.2b Clean, 2.2 MLL fix (off), 2.4 Align Stack, 2.9 Projection Matching (axis tilt up to about 1 degree), 3.1 Accelerated SIRT, ROI (off) |
| XRF and phase, registered | 1.0 Match XRF and Phase, then the steps of XRF for all of them together |
| Superlattice: vacancies and SAXS | 5.1 to 5.5, see below. For a volume, not a tilt series |

- **2.2 is off** because its angle offset and scaling belong to one beamtime. For MLL data,
  double-click it, enter your values and tick it.
- **XRF and phase, registered:** under Reconstruct choose a strong element that stays inside the image
  at every tilt, and tick the other elements. Choose the phase at the top of the Pipeline tab. Both
  as measured. 1.0 corrects the shift between them at every tilt, puts them on one grid (the smaller
  pixel, the common field of view) and leaves out tilts where the phase does not look like the maps.
  The element then leads the alignment, and the phase gets exactly the same moves.
- **Use the registered preset whenever there is XRF.** Phase often lacks its slow variations, so its
  center of mass is a poor guide. In tests, phase alone aligned well on a chip but not on a sample of
  nanoparticle lattices, where the registered preset worked. Check the result of "Phase only" by eye.

## Particle superlattices (5.1 to 5.5)

For a volume, such as FIB-SEM, with bright particles in a darker matrix. The particle positions must
lie on a body-centered grid; vacancies may be ordered over a larger cell.

| Step | What it does | Leaves in its run folder |
|---|---|---|
| 5.1 Grain and Lattice | masks the grain, finds the lattice from the 3D Fourier transform, follows its bending | `lattice.npz` |
| 5.2 Align to the Lattice | turns the lattice axes onto x, y and z | `lattice.npz` |
| 5.3 Sites, Vacancies, q4/q6 | decides for every site if it has a particle; sorts sites into framework and vacancy networks; tests if the vacancies are ordered | `sites.csv`, `particles.csv`, `summary.json` |
| 5.4 SAXS Curve and k-Space | averages the Fourier transform over all directions; compares with a measured curve if you give one | `saxs.csv`, `saxs.png` |
| 5.5 Segment Gold, Matrix and Pores | random forest (as 4.9), trained on the particles of 5.3 | `forest.npz`, `summary.json` |

Set the gray values of the matrix in 5.1 first. Everything else can stay as it is for 10 to 20 nm
particles. 5.5 needs the `segment` environment of Tomviz-HXN-Functions. The edge that 5.1 prints is
the spacing of the grid of positions. If the vacancies are ordered, the lattice constant is a
multiple of it, which 5.3 prints.

## Run a pipeline again without Dragonfly

    python replay.py PIPELINE.json DATA.mrc --results FOLDER

runs the same steps with the same code as the panel. Use the Python of the `tomobar` environment.
`FOLDER\record.json` holds the SHA-256 of the data, every setting, a fingerprint of the code of each
step, and the results. Pipelines with a Segment step or a second dataset need the panel.

## Not included

- The interactive panels (such as the side-by-side comparison in 3.8). The operators run with the
  settings you enter.
- The segmentation (4.x) and other (5.x) operators of Tomviz-HXN-Functions. Steps 5.1 to 5.5 here are
  the plugin's own.
- The Scan button of 2.2: enter the values of the stage fit yourself.
- Scan IDs: 1.0 and 1.6 to 1.8 match images by tilt angle.

## License

GPL-3.0, like Tomviz-HXN-Functions. `ReconstructDFM.py` is derived from Tomviz (BSD license, in
`own_operators/LICENSE-Tomviz.txt`). Dragonfly is a product of Comet and is not part of this project.
