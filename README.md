
# Quantifying plant root & shoot lengths

This pipeline takes scans of agar plates with Arabidopsis seedlings, and measures the root and shoot length
of each plant. If the same plates are scanned at several timepoints, it also follows each plant over time.

<img src="figures/screenshot_plant-analysis.png" width=50%><br>
***Figure.** Example of length measurements.*

It uses four steps, which you run one after the other:
1. **segment**: a trained neural network (U-Net) finds the roots, shoots, seeds and leaves in the images.
2. **platearea**: finds the area of each plate, so that edges of the dish are ignored.
3. **edit** (manual): check each plate, and correct the segmentation where needed, in a window that opens on
   your screen.
4. **analyze**: measures the length of each root and shoot, and makes tables and plots.

## Installation

You only need to do this once.

If you already have this software installed, and want to update it to a newer
version, see [the update section](#updating-to-a-newer-version).

**1. Install conda**, if you don't have it yet
(see [these instructions](https://www.biodsc.nl/posts/installing_conda_python.html#how-to-install-conda)).

**2. Download this repository**: click the green "<> Code" button on GitHub, choose "Download ZIP" and unzip it.
Or use git:

```bash
git clone https://github.com/Jintram/2025_Root-length.git
```

**3. Install the required software.** Open a terminal, go to the folder of this repository, and create the
conda environment (this can take a few minutes):

```bash
cd /path/to/2025_Root-length
conda env create -f environment.yml
```

*Technical note: this also installs the custom-written [Cheeky-cells](https://github.com/Jintram/Cheeky-cells)
repository (version is locked), and the code of this repository itself.*

**4. Download the trained network** from [SURFdrive](https://surfdrive.surf.nl/s/z8mj9cRnmzRZwsA)
(`modelUNet20260619_2100__trained0d19h46m.pth`, 124 MB). Move the downloaded file into the folder `models/` of this
repository, so that it is at `2025_Root-length/models/modelUNet20260619_2100__trained0d19h46m.pth`.
Don't rename it: the `segment` step looks for exactly this file name. (Your browser usually saves downloads in your
`Downloads` folder.)

## Run the example

*The example images are not online yet. Until then, put a few of your own images in a folder `example_input/`,
inside the folder of this repository.*

In the terminal, go to the folder of this repository, and activate the environment:

```bash
cd /path/to/2025_Root-length
conda activate root-length
```

Then run the four steps. They read the images from `example_input/` and put the results in `example_output/`,
both in the folder you are in (this is why you go to the folder of this repository first).


**1. Segment the images:**

```bash
python -m root_length.pipeline_go segment example_input example_output
```

This works as is on a Mac with Apple Silicon. On other computers, add one of these to the command:
- With an NVIDIA graphics card: `--target_device cuda`
- Without one (slower): `--target_device cpu --tile_size 1024 --batch_size 1`

If the script stops because it runs out of memory, also add `--tile_size 1024 --batch_size 1`.
This processes the image in parts, and gives practically the same result.

**2. Find the plate area:**

```bash
python -m root_length.pipeline_go platearea example_input example_output
```

**3. Check and correct the plates:**

```bash
python -m root_length.pipeline_go edit example_input example_output
```

A window opens with the first plate. The most important tools are:
- **Root/shoot border**: hover where the border between root and shoot should be, press `r` or `t` to draw it,
  and `u` to apply it.
- **Plate area**: select the `mask_rect` layer (bottom left) to drag the rectangle; segmentation outside it is
  ignored. Press "Save + reload plate" to see the effect.
- **Preview analysis result**: shows what step 4 will measure, without saving anything.
- **Plant tracking** (time series only): if a plant is linked to the wrong plant at the earlier timepoint, hover
  over its circle and press `c`, then hover over the right square and press `c` again. Each plant keeps
  its own color in every plate of the series, so its circle and square have the same color.
  *Renumber this plate* makes the plant numbers 1, 2, 3, ... again across all timepoints, keeping the links;
  run the analysis again afterwards so the tables use the new numbers.
- **Next plate**: close the window (`Cmd+W` on a Mac, `Ctrl+W` otherwise); this saves your corrections and
  opens the next plate. Press `h` to go back to the previous plate and `q` to stop (neither saves the current
  plate); you can start the step again later, and jump to a plate with `j`.

Each button shows its keyboard shortcut. The editor is explained in more detail in
[readme_detailed_legacy.md](readme_detailed_legacy.md#manually-correct-the-segmentation-masks).
You can skip this step, but the root/shoot border is often not right without corrections.

**4. Measure the plants:**

```bash
python -m root_length.pipeline_go analyze example_input example_output
```

**5. Look at the results** in `example_output/`:

| File or folder | Contents |
|---|---|
| `LEN/all_samples_lengths.xlsx` | measurements of all plates, one row per plant |
| `LEN/data/` | the same, one `.tsv` file per plate |
| `LEN/lenplots/` | plot per plate: check here whether the lengths were measured correctly |
| `SEG/plots/` | plot per plate of the segmentation (step 1) |
| `SEG/segfiles/` | the segmentation of each plate, including your corrections (used by steps 2-4) |
| `SEG/segfiles/plant_tracking.csv` | for time series: which plant is which, at each timepoint |

Lengths are given in pixels; the columns in mm are still empty.

## Run it on your own images

Use the same four commands, with your own input and output folder. Use the same two folders for all steps.

Give the full path of both folders; then it doesn't matter which folder the terminal is in. Put quotes around a
path that contains spaces. For example:

```bash
python -m root_length.pipeline_go segment "/Users/me/My data/plates" /Users/me/results_plates
```

(Tip: on a Mac, you can drag a folder from Finder into the terminal to type its full path.)

- The input folder may contain subfolders; the output folders `SEG/` and `LEN/` get the same subfolders.
- Use file names that describe the sample, because they end up in the tables.
- **Time series**: to follow plants over time, file names must start with `plate-<id>_t-<ddd>-<hh>_`, e.g.
  `plate-0033_t-001-04_20261117batch33_col0-MeOH-D2.tif`. Here `<id>` is a 4-digit plate number (unique within the
  input folder), and `<ddd>-<hh>` the days and hours after seeding. Other files are analyzed without tracking.
  See [readme_detailed_legacy.md](readme_detailed_legacy.md#filenames-for-time-series-tracking-plants-over-time)
  for details.
- What is kept when you run a step again:
  - **segment** overwrites the segmentation, *including your corrections from step 3*.
  - **platearea** keeps plate areas that are already there (e.g. corrected by hand). Add `--overwrite True` to
    compute them again.
  - **analyze** overwrites its results; run it again after every round of corrections.
- The first time a segmentation file is changed, a backup is made next to it (`.bak`).

## Change the settings

Add `--<name> <value>` to a command to change a setting, like `--target_device cuda` above. You can add more than
one. For example, to use a wider margin at the top of the plate:

```bash
python -m root_length.pipeline_go platearea example_input example_output --margin_top 0.15 --overwrite True
```

You can find all settings, with their default values, here:
- **segment**: `Phase3Config`, in [Cheeky-cells](https://github.com/Jintram/Cheeky-cells/blob/main/cheeky_cells/orchestrators/orchestrate_phase3_clean.py).
  You normally don't need to change these, except to use another network: `--model_checkpoint_to_load models/<name>.pth`.
- **platearea**: the arguments of `compute_and_save_mask_rect_all`, in
  [edit_segfiles.py](root_length/functions_pipeline/edit_segfiles.py) (margins, `min_expected_area`, `overwrite`);
  the margins are explained in [readme_detailed_legacy.md](readme_detailed_legacy.md#determine-roi-recteangles).
- **analyze**: `ConfigPipeline`, in [config.py](root_length/functions_pipeline/config.py), e.g. `--dpi_plots 300`
  for smaller plots.

The values that the commands use when you don't give a setting are in
[pipeline_go.py](root_length/pipeline_go.py).


## Updating to a newer version

This installs the new version as if it were a fresh installation, so it doesn't matter how you installed the
older version.

**Before you start:** if you changed or added files inside the folder of this repository (e.g. your own scripts),
copy them to another folder first. Your images and results are not affected, as long as they are outside this folder.

Then follow option A or B. If you are not sure which one applies to you, use option A.

### Option A: you downloaded this repository as a ZIP (or you're not sure)

1. Download the new version: click the green "<> Code" button on GitHub, choose "Download ZIP" and unzip it. Use
   this new folder from now on; you can delete the old folder (after copying your own files out of it, see above).

2. Open a terminal and go to the new folder:

   ```bash
   cd /path/to/new/2025_Root-length
   ```

3. Install the required software again (this can take a few minutes). Run these three commands one by one:

   ```bash
   conda deactivate
   conda env remove -n root-length -y
   conda env create -f environment.yml
   ```

   If the second command gives the error `EnvironmentLocationNotFound`, that's fine (you didn't have this
   environment yet): just run the third one.

4. Download the trained network again from [SURFdrive](https://surfdrive.surf.nl/s/z8mj9cRnmzRZwsA), and move it
   into the folder `models/` of the new folder.

5. Activate the environment, and you're ready:

   ```bash
   conda activate root-length
   ```

### Option B: you downloaded this repository with `git clone`

1. Open a terminal and go to the folder of this repository:

   ```bash
   cd /path/to/2025_Root-length
   ```

2. Download the new version:

   ```bash
   git pull
   ```

   If this gives an error, use option A instead.

3. Install the required software again (this can take a few minutes). Run these three commands one by one:

   ```bash
   conda deactivate
   conda env remove -n root-length -y
   conda env create -f environment.yml
   ```

   If the second command gives the error `EnvironmentLocationNotFound`, that's fine (you didn't have this
   environment yet): just run the third one.

4. Download the trained network again from [SURFdrive](https://surfdrive.surf.nl/s/z8mj9cRnmzRZwsA), and move it
   into the folder `models/` of this repository. If your computer asks whether to replace the existing file,
   choose yes.

5. Activate the environment, and you're ready:

   ```bash
   conda activate root-length
   ```

*Note: older versions used the environment `cheeky-all`. From now on, use `conda activate root-length` instead.
If you use the scripts from Python (e.g. Spyder or Jupyter), restart Python after updating.*


## Advanced

- **Run from Python**: [pipeline_example_v2.py](pipeline_example_v2.py) and the scripts in [projects/](projects/)
  run the same steps interactively (e.g. in VS Code or Spyder). Adjust the paths in these files first.
  [readme_detailed_legacy.md](readme_detailed_legacy.md) explains all steps in detail.
- **How the lengths are determined**: see [documentation_technical.md](documentation_technical.md).
- **Retrain the network**: see [segmentation_training/](segmentation_training/) and
  [Cheeky-cells](https://github.com/Jintram/Cheeky-cells).
- **Developers**: tests are in `tests/`, run them with `pytest tests/`.

## To do

- **Model file**: put it online in a more permanent place than SURFdrive.
- **Example data**: add example images and a frozen example output.
- **Lengths in mm**: set the pixel size.
- Improve the cropping procedure (use another ML model to detect foreground/background?)

## LLM attribution

Parts of this repository were written with the assistance of a large language model (Claude, Anthropic), used as a
coding assistant for code editing, refactoring, documentation, and writing of tests.

All essential algorithms (in particular the pre-processing of the segmentation masks, the skeletonization-based
determination of root and shoot lengths, and the resulting quantifications) were designed, reviewed, and validated
by the authors. AI-generated code was inspected before being committed, and analysis output was checked against
manual inspection of the images. Exceptions are the command line runner ([pipeline_go.py](root_length/pipeline_go.py))
and this readme: these were largely written by Claude (Opus 5.5), and have currently been checked less extensively.

Context provided during each session to Claude is listed in [claude.md](claude.md). Tests that were generated by the
assistant are marked as such by their file names (`tests/test_byclaude_*.py`).

## License

This repository is released under the MIT license, see [LICENSE](LICENSE).

In short: you are free to use, modify, and redistribute this code, including for commercial purposes, as long as the
copyright notice and the license text are kept with it. The code comes without any warranty.

If you use these scripts for work that you publish, a citation is much appreciated (though the license does not
require it).

Note that the segmentation itself is performed by the separate [Cheeky-cells](https://github.com/Jintram/Cheeky-cells)
package, which carries its own license terms.
