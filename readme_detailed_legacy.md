

*This is the older, detailed walkthrough of running the pipeline from Python.
To run it from the command line, see [README.md](README.md).*

--------------------------------------------------------------------------------

# Quantifying plant root & shoot lengths

--------------------------------------------------------------------------------

## Project description

Color images of plants were taken using a scanner (a basic consumer model), 
with the aim of determining root and shoot lenghts from these color pictures.

### Part 1 segments plants

We use machine learning scripts (from the package [Cheeky-cells](https://github.com/Jintram/Cheeky-cells/), a set of scripts that allow training and 
segmenting of images) to segment the plant images.

<img src="figures/example_plant_segmentation.png" width=50%><br>
***Figure.** Original image and segmentation overlay (shifted a few pixels to the 
right for visualization purposes). 
White is the root, green is the shoot, brown is the seed, and dark green are leaves (as determined by 
the segmentation). Minor artifacts can be addressed during manual correction
with a napari GUI. In this example, the right-most plant couldn't be
segmented properly.*

### Part 2 quantifies root & shoot lengths

We use the segmentation files from part 1 as input to determine the length of the root and shoot from each plant.

<img src="figures/screenshot_plant-analysis.png" width=50%><br>
***Figure.** Example of length measurements.*

<img src="figures/GUI_napari_screenshot.png" width=50%><br>
***Figure.** Screenshot of the GUI that allows manual corrections to 
the segmentation using a customized Napari window. It also includes a preview
of the length analysis result.*

The length measurement is based on skeletonization of the segmentation.
The longest path through the skeleton is taken as the length
of the respective tissue.


<img src="figures/root_length_skeleton.png" height=300><br>
***Figure.** Illustration of how length is determined. White and green
outline the segmented root and shoot respectively. Yellow, red
and grey lines show the [topological skeleton](https://en.wikipedia.org/wiki/Topological_skeleton). 
The red part is the longest path
belonging to root tissue. Root length is determined from the red part,
based on pixel-to-pixel distances.*

See below for more details.

--------------------------------------------------------------------------------

## Setup

### Environment and "cheeky_cells"

I'm using the same environment as the [Cheeky_cells](https://github.com/Jintram/Cheeky-cells) package
to run these scripts. For installation instructions of that environment,
[see that repository](https://github.com/Jintram/Cheeky-cells).

```
conda activate cheeky-all
```

You will also need to install the [Cheeky_cells](https://github.com/Jintram/Cheeky-cells) package, 
see the [same url](https://github.com/Jintram/Cheeky-cells) as above. 

The Cheeky_cells package performs the segmentation.

### Download the scripts


To use them, you will need to put the scripts in this repository on your computer.

You can download them using the green "<> Code" button at the right top, and press "download zip".

A more advanced option is to set up git and clone the repository to your local computer, see below.

```
# Navigate to the directory you'd like to install the scripts
cd /path/to/your/directory

# Clone the repository using git
git clone git@github.com:Jintram/2025_Root-length.git
cd 2025_Root-length
```

Then, you need to run the following command (replace `/path/to/script/directory` by the actual path):

```
pip install -e /path/to/script/directory
```

### Updating to the latest version

First make a backup of any scripts you edited inside the repository folder.

**If you downloaded the zip:** download it again, and run `pip install -e /path/to/script/directory`
again (in the same conda environment), using the path of the new folder.

**If you used git:**

```
cd /path/to/your/directory/2025_Root-length
git pull
```

Afterwards, restart Python (or your Spyder/Jupyter kernel).

--------------------------------------------------------------------------------

# Technical script structure & rationale

--------------------------------------------------------------------------------

See the file [documentation_technical.md](documentation_technical.md)

--------------------------------------------------------------------------------

# How to use

--------------------------------------------------------------------------------

## Input/output directories

### Expected input folders

- You have your raw image data organized in a directory, which may also have
subdirectories that contain image data.

    For example:

    - `<directory_with_raw_data>`
        - `<some_folder>`
            - `your_file.tif`
            - `(..)`
        - `<some_other_folder>`
            - `<yet_another_folder>`
                - `yet_another_file.tif`
                - `(..)`
        - `(..)`
        - `your_other_file.tif`

#### Filenames for time series (tracking plants over time)

If the same plates are imaged at several timepoints, plants can be followed
over time (each plant gets a `track_id` that stays the same for all
timepoints). For this, filenames must *start* with

`plate-<id>_t-<ddd>-<hh>_<anything else>.tif`

- `<id>` is the plate ID, always precisely 4 digits (leading zeros required),
  e.g. `0033`. It must be unique among all files analysed together (ie within
  one input directory, including its subfolders).
- `<ddd>-<hh>` is the time after seeding: 3 digits for days and 2 digits for
  hours (00-23), leading zeros required. E.g. `001-04` is 1 day and 4 hours;
  if hours aren't needed, use `00`.
- filenames don't have spaces.

Example: `plate-0033_t-001-04_20261117batch33_col0-MeOH-D2.tif`.

Files whose names don't follow this convention are analysed as before, just
not tracked.
        
### Output folders that will be generated

- The script will create two output folders, for which you need to specify a
location. It is convenient to create a new output folder, separate from the 
input folder (referred to below by `your/output/folder/`). The two output folders, `LEN` and `SEG` 
(names can be further customized), then look as follows:

- `your/output/folder/`
    - `SEG/`
        - `SEG/plots`  mirrors the original directory structure, where instead
        of pictures of plates, *there are plots showing the segmentation of the plants
        on top of the original image.*
        - `SEG/segfiles` mirrors the original directory structure, where instead
        of pictures of plates, *there are `.npz` datafiles, which each hold information 
        about the segmentation.*
        - `SEG/segfiles/plant_tracking.csv` (only for time series) lists one
        anchor point per plant per image (`row`, `col` in the original image)
        with its `track_id`. It is generated automatically and corrected in the
        editor (see below); it can also be opened in Excel.
    - `LEN/`
        - `LEN/all_samples_lengths.xlsx` is a summary file which holds the plant root
        lengths for all analyzed plates from the input folder. You can use this for 
        plotting. Metadata about conditions can be added based on file and subfolder
        names.
        - `LEN/data` mirrors the original directory structure, where instead
        of pictures of plates, *there are `.tsv` files, which list the plant lengths
        in the plate. (Plants are assigned unique IDs.)*
        - `LEN/lenplots` mirrors the original directory structure, where instead
        of pictures of plates, *there are plots showing the plates with projected on top
        the lengths of each plant.*    

Because `LEN/data` contains a `.tsv` file for each plate, you can later
easily combine data from multiple datasets that were analyzed separately.


-----------------------------------------------------------------------------

## Part 1: Segmentation

### Loading libraries and setting up

This section describes how a segmentation run is 
executed. This is referred to as "phase 3" ("phase 1" is annotation of 
training data, and "phase 2" is training the segmentatino network).

Import the 'orchestrator', that module provides functions that calls the correct parts
of the scripts in this library.

```
# import library for machine learning segmentation
import cheeky_cells.orchestrators.orchestrate_phase3_clean as o3
```

In addition, several plotting functions are supplied in library that
can be used to visualize the end result of the segmentation. 
Import the plotting library:

```
# import additional plotting functions
import cheeky_cells.plotting.plotting as pp
```

It is also convenient to define a custom color palette for the output.
This can be done as follows:

```
# Define a custom color palette 
# Define the colors as an array of hex codes; this will correspond to 
# classes that are segmented
custom_colors_plantclasses = [
    '#000000', # class 0, background, black
    '#90EE90', # class 1, shoot, green
    '#FFFFFF', # class 2, root, white
    '#A52A2A', # class 3, seed, brown
    '#006400', # class 4, leaf, dark green
    '#FF0000', # bright red color for corrections
]

# now convert to ListedColormap 
from matplotlib.colors import ListedColormap
cmap_custom_plantclasses = ListedColormap(custom_colors_plantclasses)
```

### Configuration

Before running the script, some parameters need to be set manually.
This can be done by using the function `o3.Phase3Config()`.
This creates python object that stores parameters that tell
the scripts how to perform the run.

A typical configuration will look as the following example:

```
config3_ara_root = o3.Phase3Config(
    segmentation_dir = \
        '/Users/m.wehrens/Data_notbacked/2025_hypocotyl_images/SEG_2026_highresmodel-crop_TESTSET/',
    nr_classes = 5,
    nr_channels_input = 3, # (input is rgb, so 3 channels)
    model_checkpoint_to_load = \
        '/Users/m.wehrens/Data_UVA/2025_10_hypocotyl-root-length/TRAININGDIR_SET-1n2_20260618_cleaned/models/modelUNet20260619_2100__trained0d19h46m.pth',
    bg_percentile = 10,
    data_path_input = \
        '/Users/m.wehrens/Data_notbacked/2025_hypocotyl_images/DATA/tif/high_res/20250527/',
    fn_specific_preprocessing = None, # pp_ara.preprocess_getbbox_insideplate2,
    fn_plotting = pp.overlayplot,
    cmap_custom = plt_ara.cmap_custom_plantclasses,
    DPI_plots = 1200
)
```

The name `config3_ara_root` is arbitrary. In this example, the 3 refers to phase 3,
and `ara_root` to the type of data we're processing.

Using Python's `help(o3.Phase3Config)` function will give you documentation
on the parameters.
An excerpt for the parameters used above:

```
# Explanation of some o3.Phase3Config parameters you can use:

segmentation_dir : str
    Directory where segmentation output will be put. Holds
    segfiles/<subdir>/, plots/<subdir>/, and log_segmentation.yaml.
    <subdir>/ will mimic the original subdirectories of the data input dir.
nr_classes : int
    Number of different classes (things) to segment.
nr_channels_input : int
    Type of input, typically 1 for gray scale, and 3 for color images.
model_checkpoint_to_load : str
    Path to already trained model (.pth file) to be used for segmentation,
    e.g. <training_dir>/models/modelUNet20251026_1027.pth.
bg_percentile : int
    Determines how images are normalized before shown to ML network.
    The percentile determines what is considered background, which will
    be subtracted to normalize the image intensity range.
data_path_input : str
    Path to directory with images to segment. May contain subdirectories
    with images.
fn_specific_preprocessing : Callable | None
    Optional preprocessing function that pre-processes all images to be
    segmented. Should look like:
    `img_toseg_prepr, prepr_info = config.fn_specific_preprocessing(img_toseg)`
    Where `img_toseg` and `img_toseg_prepr` are input and output image,
    `prepr_info` is additional information generated that also gets
    stored later in npz.
fn_plotting : Callable | None
    If set, plots will be made using this function. Should look like:
    `fig, ax = config.fn_plotting(img, pred, cmap, ..)`
    where **config.extraplottingparams will be passed to the function as well.
cmap_custom : ListedColormap | None
    Custom cmap of type matplotlib.colors.ListedColormap can be provided
    for predicted segmentation masks. If None, a default cmap will be used.
DPI_plots : int
    Optional; DPI used for plots.
```

On other machine's than new macbooks, the `target_device` must be set properly, 
see below.

```
# The target device parameter must be set properly

target_device : str
    Torch device that the model and image tensors are moved to;
    'mps' (Apple Silicon), 'cuda' (NVIDIA) or 'cpu'. Note that 'cpu' will
    typically work on all machines, but will be very slow. Use 'mps' or
    'cuda' if available.
```

### Compiling list of image files to segment.

To start segmentation, the pipeline requires you to first compile a list of the 
images in your data directory, which can be done with 

```
# Compile the list of files to segment
config3_ara_root = o3.collect_filelist(config3_ara_root)
```

this will store a file list into the configuration object. 

If you like, you can inspect that file list,

```pycon
>>> config3_ara_root.df_metadata

	subdir	filename	segmentation_channel	train_or_test
0	.	20250530_OY_07.tif	all	
1	.	20250527_OY05.tif	all	
2	.	20250527_OY11.tif	all	 
(..)

```

The `segmentation_channel` and `train_or_test` are for advanced purposes, ie in case
you want to re-use this data for training. They can be left empty.

For a default segmentation run, `<yourconfig>.df_metadata` serves as a file list for all
the files you want to segment (in pandas dataframe format).

### Running the pipeline

Running the command `o3.segment_all_files(<yourconfig>)` will 
now automatically start segmenting the images in the folder 
set by `<yourconfig>.data_path_input` 
(using aforementioned `<yourconfig>.df_metadata` as file list).

Additional arguments to the `o3.segment_all_files()` function are
`max_files_to_process` and `overwrite_files=True` (see also
`help(o3.segment_all_files)`):

```    
# optional settings for segment_all_files()

overwrite_files: 
    Boolean indicating whether to overwrite existing segmentation files.
max_files_to_process: 
    Maximum number of files to process. If None, process all files. 
    Intended for testing purposes.
```

The output will be saved to the directory 
`<yourconfig>.segmentation_dir`, which will contain two subfolders, `segfiles` and `plots`.
See the section "Output folders that will be generated" 
(the `segmentation_dir` in this case is `SEG/`).

-----------------------------------------------------------------------------

## Part 2: manual correction + length analysis 

### importing libraries

To start the analysis, you'll first need to import specific scripts from
this repository. This can be done via the usual python import statements:

```
# Import root analysis libraries
import root_length.functions_files.filelisting as pl_flist
import root_length.functions_pipeline.analyze_plate as pl_analyze
import root_length.functions_pipeline.edit_segfiles as pl_edit
```

### Compiling your list of files to analyze

#### Get list of plate pictures to analyze

You can now determine which files to analyze, by 
running the following command.

```
# Compile a list of files to analyze
df_filelist, metadata_toseg_filepath = \
    pl_flist.gen_metadatafile_segfiles(
        directory_inputfiles=/directory/with/seg/files/,
        directory_outputfiles=/directory/to/put/output/,
    )
```

`directory_inputfiles` needs to point to **the subdirectory with the
segmentation files**, or `SEG/segfiles` in the above overview.

You can also supply an output directory (`directory_outputfiles`),
where an excel version of the file list will
be stored.

`df_filelist` now is a dataframe with all files, 
and `metadata_toseg_filepath` holds the path where an excel with that information
is saved (if any).

#### Determine ROI recteangles

<img src="figures/screenshot_dish_artifacts.png" width=50%><br>
***Figure.** Non-plant segmentation artifacts due to the dish.*

The segmentation was not trained well enough to distinguish
features from the dish in which the plants are kept. 
(Plant and dish features are sufficiently similar to make this a challenging
task.)

To handle removing dish artifacts automatically, a region of interest (ROI) can
be determined automatically, and added to the segmentation files.

To achieve this, call the function `pl_edit.compute_and_save_mask_rect_all()`:

```
# Determine ROIs on the plates
pl_edit.compute_and_save_mask_rect_all(
    df_filelist=df_filelist,
    dir_inputfiles=/directory/with/seg/files/,
    dir_imagefiles=/directory/with/image/files/
)
```

As input, this requires the file list (`df_filelist` argument), 
where to find the segmentation files
(through `dir_inputfiles`, same as for `gen_metadatafile_segfiles()`),
and the directory with the original image files
(`dir_imagefiles`). 

As mentioned, the resulting ROIs will be saved to the original seg files.
They will be used automatically in the next steps of the pipeline and can
be adjusted as well.

Optionally, you can finetune the automatically generated ROI.

<img src=figures/plate_auto-ROI_margins.png width=50%><br>

*The image above shows the automatically identifed plate borders (red 
recteangle), and the margins that are automatically added (green
recteangle). Per default, the margins are 5% of the total image on the 
left and right, and 10% of the total image on the top and bottom.*

This can be customized by using the following input arguments to 
`compute_and_save_mask_rect_all()`:

```
margin_left=0.05, 
margin_right=0.05,
margin_top=0.1, 
margin_bottom=0.1
```

These margins can be supplied as a fraction (between 0 and 1) or as
a number of pixels.

Note that if the automatically calculated ROI doesn't cover 
50% of the area, ROI calculation will be forfitted, and the ROI will
be made to cover the entire plate. This setting can be changed using
`min_expected_area` (either in pixels or a number between 0 and 1 as
a fraction, default `min_expected_area=0.5`).

Once generated, the ROIs can also be adjusted manually per plate in the next step.

#### Manually correct the segmentation masks

Some plates will show artifacts in the segmentation.
Especially the root/shoot boundary is hard to determine.

Therefor, all data needs to be manually checked and ammended if necessary.

To manually check and edit the segmentation, run the following code:

```python
# Start GUI to manually check and edit the segmentation
pl_edit.edit_all_segfiles(df_filelist=df_filelist,
                         dir_inputfiles="/directory/with/seg/files/",
                         dir_imagefiles="dir_imagefiles=/directory/with/image/files/")    
```

This function requires the previously compiled `df_filelist` file list, 
the directory with segmentation files (like before), and the directory
with the original image files.

When running this code, a graphical user interface (GUI) window will pop up
(based on the python `napari` library).

<img src=figures/GUI_napari_screenshot.png width=100%><br>
*The Napari-based graphical user interface.*

On the left is the default Napari menu. You can use this to erase and draw
labeled areas. Per default, the segmetation layer is selected. If you select the
"mask_rect" layer (on the left, bottom), the layer tools will change. You
can then select the "select shapes" button on the top to adjust the ROI
recteangle. You will have to press the "save + reload" button in the right
menu to have ROI changes take effect.

Using the standard Napari buttons you can also change how the data is visualized.

In the menu on the right, I added additional options:

- Importantly, you can easily adjust the root/shoot boundary. Place the mouse
where you want the new border, and use either the "r" or "t" keyboard button to 
automatically generate a border (see [documentation_technical.md](documentation_technical.md) 
for details on the difference between "r" and "t"). 
To have changes take effect, press the "u" key.
- Offset the segmentation layers, such that the plants are visible. (For mouse
clicks, the original image serves as the point of reference.)
- You can remove small or large objects (remove smaller and remove larger buttons).
This is convenient to remove artifacts.
- You can check whether the current length analysis is correct, by using 
the "Preview analysis result". This doesn't save the information, but is 
simply to preview the result from the later analysis steps.
- For time series (see filename convention above), the "Plant tracking"
section shows which plant is which over time. Each plant has a circle
with its `track_id`; the same plants at earlier timepoints are squares,
and a line joins each circle to its square (each track has its own color). If a
plant is linked to the wrong square, hover over its circle and press "c", then
hover over the right square and press "c" again (pressing it away from any
square makes it a new plant).
If two plants were swapped, this swaps them back. The tracking layers can be
hidden in the layer list (eye icon). Links are saved along with the
segmentation, in `plant_tracking.csv`.

When done, you can navigate using one of the four buttons on the right bottom,
or press CTRL+W/CMD+W to close the viewer and automatically save the 
current corretions and proceed with the next plate.

If all plates in this data set are checked, you can proceed with the next
step.

#### Analyze the data

You can now run the analysis using the following code. First set up
another configuration parameter for the length pipeline:

```python
# Import a configuration tool
from root_length.functions_pipeline.config import ConfigPipeline

# Set up configuration 
config_pipeline = \
    ConfigPipeline(
        # Smooths the root/shoots to avoid spurious branching
        smoothing_diskradius=5,
        dilation_radius_maximum=15,
        dpi_plots=1200
        )
```

Here, `smoothing_diskradius` sets the amount by which the tissues are 
"smoothed" (technically, it's a morphological closing operation with disk
of this radius), `dilation_radius_maximum` is a maximum radius by which potential
gaps in the tissue (e.g. because another tissue such as a seed
splits the root in two) are attempted to be closed (gaps of twice
this radius can be closed, so this parameter should be on the order
of half the gaps that are expected, too large gaps should not be attempted
to be closed), `dpi_plots` sets the resolution for the plots that 
will be generated (`1200` allows proper visual inspection of
the analysis).

Then, the analysis can be run using the command:

```python
# Run the analysis
pl_analyze.analyze_all_plates(
    df_filelist=df_filelist,
    output_dir="/directory/to/put/output/",
    config_pipeline=config_pipeline)
```

The input arguments required are `df_filelist`, the list of files to be analyzed,
`output_dir`, where to store the output of the analysis, and `config_pipeline`,
which is defined above.

Finally, you need to run:

```python
# Gather all data
pl_analyze.generate_df_all(
    df_filelist=df_filelist, 
    datadir="/directory/to/put/output/")
```

Which will loop over all the samples in `df_filelist`, 
load the `.csv` data, and compile one big dataframe 
with all data. It will export that data to `datadir`.
(This function is independent from the 
previous functions, so in advanced use cases it allows you to combine
data from multiple separate analyses, if you collect
your data in the same folder and generate a new
df_filelist.)

As described in the overview at the beginning, together, the functions `analyze_all_plates()` 
and `generate_df_all()` will 
output files to the `output_dir`, which will then look as follows:

- `/directory/to/put/output/` (called `LEN/` in the text above)
    - `LEN/all_samples_lengths.xlsx` is a summary file which holds the plant root
    lengths for all analyzed plates from the input folder. You can use this for 
    plotting. Metadata about conditions can be added based on file and subfolder
    names.
    - `LEN/data` mirrors the original directory structure, where instead
    of pictures of plates, *there are `.tsv` files, which list the plant lengths
    in the plate. (Plants are assigned unique IDs.)*
    - `LEN/lenplots` mirrors the original directory structure, where instead
    of pictures of plates, *there are plots showing the plates with projected on top
    the lengths of each plant.*    

You can now inspect and visualize data with your favorite tools,
e.g. by loading `all_samples_lengths.xlsx`.

-----------------------------------------------------------------------------

# Installation instructions for developers

-----------------------------------------------------------------------------

- Contributors additionally install: `mamba install -c conda-forge pytest ruff`

-----------------------------------------------------------------------------

# Potential things to improve

-----------------------------------------------------------------------------

- Improve the cropping procedure (use another ML model to detect foreground/background?)

-----------------------------------------------------------------------------

# LLM attribution

-----------------------------------------------------------------------------

Parts of this repository were written with the assistance of a large language model
(Claude Opus 5, Anthropic), used as a coding assistant for code editing, refactoring,
documentation, and writing of tests.

All essential algorithms — in particular the pre-processing of the segmentation masks,
the skeletonization-based determination of root and shoot lengths, and the resulting
quantifications — were designed, reviewed, and validated by the authors.
AI-generated code was inspected before being committed, and analysis output was
checked against manual inspection of the images.

Context provided during each session to Claude is listed in [CLAUDE.md](CLAUDE.md).
Tests that were generated by the assistant are marked as such by their file names
(`tests/test_byclaude_*.py`).

-----------------------------------------------------------------------------

# License

-----------------------------------------------------------------------------

This repository is released under the MIT license, see [LICENSE](LICENSE).

In short: you are free to use, modify, and redistribute this code, including
for commercial purposes, as long as the copyright notice and the license text
are kept with it. The code comes without any warranty.

If you use these scripts for work that you publish, a citation is much
appreciated (though the license does not require it).

Note that the segmentation itself is performed by the separate
[Cheeky_cells](https://github.com/Jintram/Cheeky-cells) package, which carries
its own license terms.

-----------------------------------------------------------------------------