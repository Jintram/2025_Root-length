
"""Run the root length pipeline from the command line, one step at a time.

Usage:
    python -m root_length.pipeline_go <step> <dir_input> <dir_output> [--<name> <value> ...]

<dir_input> holds the plate images (may have subfolders), <dir_output> gets the results.
Use the same two directories for every step, and run the steps in this order:

    segment    find roots, shoots, seeds and leaves     -> <dir_output>/SEG/
    platearea  find the plate area in each image          (stored in the SEG/segfiles)
    edit       check and correct each plate in napari     (manual, optional but recommended)
    analyze    measure root and shoot lengths           -> <dir_output>/LEN/

Optional settings (--<name> <value>):
    segment    fields of Phase3Config (cheeky_cells), e.g. --target_device cpu
    platearea  arguments of edit_segfiles.compute_and_save_mask_rect_all, e.g. --margin_top 0.15
    analyze    fields of ConfigPipeline (functions_pipeline/config.py), e.g. --dpi_plots 300

Code written by Claude Opus 5.5 (Anthropic), based on pipeline_example_v2.py and the
project scripts in projects/.
"""

################################################################################
# %% Libraries

import dataclasses
import os
import sys
from pathlib import Path

import root_length.cli_helpers as pl_cli
    # import importlib; importlib.reload(pl_cli)
import root_length.functions_files.filelisting as pl_flist
    # import importlib; importlib.reload(pl_flist)
import root_length.functions_pipeline.analyze_plate as pl_analyze
    # import importlib; importlib.reload(pl_analyze)
import root_length.functions_pipeline.edit_segfiles as pl_edit
    # import importlib; importlib.reload(pl_edit)
import root_length.functions_pipeline.utils as pl_utils
from root_length.functions_pipeline.config import ConfigPipeline

################################################################################
# %% Configuration

# Model used, unless --model_checkpoint_to_load is given (in models/ of this repository)
CURRENT_MODEL = str(Path(__file__).parent.parent /
                    'models/modelUNet20260619_2100__trained0d19h46m.pth')

################################################################################
# %% Steps


def run_segment(dir_input, dir_output, params):
    """Segment all images in dir_input into <dir_output>/SEG/ (cheeky_cells phase 3)."""

    # Imported here, so the other steps don't need to load pytorch
    import cheeky_cells.orchestrators.orchestrate_phase3_clean as o3
    import cheeky_cells.plotting.plotting as pp

    # Set up the configuration, then apply the command line settings
    config3 = o3.Phase3Config(
        segmentation_dir=os.path.join(dir_output, 'SEG/'),
        nr_classes=5,
        nr_channels_input=3,  # (input is rgb, so 3 channels)
        model_checkpoint_to_load=CURRENT_MODEL,
        bg_percentile=10,
        data_path_input=dir_input,
        fn_specific_preprocessing=None,
        fn_plotting=pp.overlayplot,
        cmap_custom=pl_utils.cmap_plantclasses,
        DPI_plots=1200,
    )
    config3 = dataclasses.replace(config3, **params)

    # Collect the files, and segment them
    config3 = o3.collect_filelist(config3)
    o3.segment_all_files(config3, overwrite_files=True)


def get_filelist(dir_output):
    """List the segfiles in <dir_output>/SEG/segfiles/ (also saved as xlsx in LEN/)."""

    # The list is rebuilt for each step, so steps don't depend on a file of an earlier one
    df_filelist, _ = pl_flist.gen_metadatafile_segfiles(
        directory_inputfiles=os.path.join(dir_output, 'SEG/segfiles/'),
        directory_outputfiles=os.path.join(dir_output, 'LEN/'),
    )

    return df_filelist


def run_platearea(dir_input, dir_output, params):
    """Store the plate area (`mask_rect`) in each segfile; labels outside it are ignored later."""

    # Rects that are already there (e.g. corrected by hand) are kept, unless --overwrite True
    df_filelist = get_filelist(dir_output)
    pl_edit.compute_and_save_mask_rect_all(
        df_filelist=df_filelist,
        dir_inputfiles=os.path.join(dir_output, 'SEG/segfiles/'),
        dir_imagefiles=dir_input,
        **params,
    )


def run_edit(dir_input, dir_output, params):
    """Open each segfile in the napari editor, to check and correct it."""

    # The editor has no settings to change from the command line
    if params:
        sys.exit(f"The step 'edit' takes no settings, got: {list(params)}")

    # Edit; changes are saved into the segfiles
    df_filelist = get_filelist(dir_output)
    pl_edit.edit_all_segfiles(
        df_filelist=df_filelist,
        dir_inputfiles=os.path.join(dir_output, 'SEG/segfiles/'),
        dir_imagefiles=dir_input,
    )


def run_analyze(dir_input, dir_output, params):
    """Measure root and shoot lengths of all plates, into <dir_output>/LEN/."""

    # Set up the configuration, then apply the command line settings
    config_pipeline = ConfigPipeline(
        smoothing_diskradius=5,
        dilation_radius_maximum=15,
        dpi_plots=1200,
    )
    config_pipeline = dataclasses.replace(config_pipeline, **params)

    # Measure each plate, then collect everything in one table
    df_filelist = get_filelist(dir_output)
    pl_analyze.analyze_all_plates(
        df_filelist=df_filelist,
        output_dir=os.path.join(dir_output, 'LEN/'),
        config_pipeline=config_pipeline,
    )
    pl_analyze.generate_df_all(
        df_filelist=df_filelist,
        datadir=os.path.join(dir_output, 'LEN/'),
    )


################################################################################
# %% Run from the command line

STEPS = {
    'segment': run_segment,
    'platearea': run_platearea,
    'edit': run_edit,
    'analyze': run_analyze,
}


def main():
    """Read the step and directories from the command line, and run that step."""

    # Show usage if the arguments are missing or the step is unknown
    if len(sys.argv) < 4 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)

    # Step, input and output directory, and optional settings
    step, dir_input, dir_output = sys.argv[1:4]
        # step, dir_input, dir_output = 'analyze', 'example_input/', 'example_output/'  # debug
    params = pl_cli.get_cli_params(sys.argv[4:])

    # Run it
    STEPS[step](dir_input, dir_output, params)


if __name__ == "__main__":
    main()
