
"""
Analyze all plants in a segfile, save output to plots and .tsv files.

To switch between modes of displaying plots:
%matplotlib qt
%matplotlib inline
"""


################################################################################
# %% libraries

import os
import time 

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt

# load custom scripts
import root_length.functions_pipeline.utils as pl_utils
    # import importlib; importlib.reload(pl_utils)
import root_length.functions_pipeline.preprocessing as pl_prep
    # import importlib; importlib.reload(pl_prep)
import root_length.functions_pipeline.determine_length as pl_len
    # import importlib; importlib.reload(pl_len)
import root_length.functions_files.filelisting as pl_flist
    # import importlib; importlib.reload(pl_flist)
import root_length.functions_pipeline.tracking as pl_track
    # import importlib; importlib.reload(pl_track)
from root_length.functions_pipeline.config import ConfigPipeline
    

################################################################################
# %% Load data for 1 sample

def identify_plants(img_mask_clean):
        
    # Find the separate regions of interest corresponding to individual plants
    list_img_indivplants, img_mask_bbox_lblcount, img_mask_rprops = \
        pl_prep.find_individual_plants(img_mask_clean)
    
    # Now determine the selection of QC passed plants
    sel_plants = \
        (
            # contains precisely one root
            (img_mask_bbox_lblcount[:,1] ==1) & 
            # and at least one other category
            (img_mask_bbox_lblcount[:,[0,2,3]].any(axis=1))
        )
        
    # Highlight
    # selected_bboxes = np.array(img_mask_rprops)[sel_plants]
    
    
    return list_img_indivplants, sel_plants, np.array(img_mask_rprops)

# %%

def analyze_labels(img_mask, config_pipeline):
    """
    Measure all plants in a label image, without touching disk.

    Returns `(img_mask_clean, plant_results)`. Split off from `analyze_plate` so
    that the napari editor can measure the labels it currently has on screen
    (see `napari_analysis`); `analyze_plate` wraps the file loading, the overview
    plot and the .tsv around it.
    """

    # Clean the mask
    img_mask_clean = pl_prep.clean_mask(img_mask)
        # plt.imshow(img_mask)
        # plt.imshow(img_mask_clean)
    
    # Find the plants
    list_img_indivplants, sel_plants, img_mask_rprops = \
        identify_plants(img_mask_clean)
    
    # Plot overview
    # %matplotlib qt
    # pl_prep.plot_mask_and_bboxes(labeled_mask=img_mask_clean,the_rprops=img_mask_rprops[sel_plants],curr_file=curr_file)

    # Build PlantSample objects for each QC-passed plant
    current_sample_all_plants = []
    for idx, plant_mask in enumerate(list_img_indivplants[sel_plants]):
        # idx = 0; plant_mask = list_img_indivplants[sel_plants][idx]

        root_mask = plant_mask == 2
        shoot_mask = plant_mask == 1
        
        original_bbox = \
            np.array(img_mask_rprops)[sel_plants][idx].bbox

        root_tissue = pl_len.TissueSample(
            mask=root_mask,
            anchor_mask=shoot_mask,
        )
        shoot_tissue = pl_len.TissueSample(
            mask=shoot_mask,
            anchor_mask=root_mask,
        )

        current_sample_all_plants.append(
            pl_len.PlantSample(
                root=root_tissue,
                shoot=shoot_tissue,
                plant_mask=plant_mask,
                bbox=original_bbox,
                region_label=img_mask_rprops[sel_plants][idx].label,
            )
        )
        
    # Now process all plants
    for i, sample in enumerate(current_sample_all_plants):
        # i = 1; sample=current_sample_all_plants[i]
        # i = 14; sample=current_sample_all_plants[i]
        # i = 6;  sample=current_sample_all_plants[i]
        
        # plt.imshow(sample.root.mask)
        # plt.imshow(sample.plant_mask)
        
        print(f"Currently processing plant {i+1} of {len(current_sample_all_plants)}")
        
        # Perform calculations based on this plant mask
        # and store the result in the same "plant container"
        current_sample_all_plants[i] = \
            pl_len.run_default_length_pipeline(
                plant = sample, 
                config_pipeline=config_pipeline)
        
        if current_sample_all_plants[i] is None:
            print("^ FAILED")

    return img_mask_clean, current_sample_all_plants

# %%

def analyze_plate(curr_file, config_pipeline, file_row=None, df_tracking=None):
    """
    Measure one segfile, save its overview plot and .tsv.

    With `df_tracking` (the tracking table) and `file_row` (this file's row of
    df_filelist), this file's anchors are checked/updated and each plant's
    `track_id` goes into the .tsv. Returns the (possibly updated) df_tracking
    and whether it changed.
    """
    # segfile_path = "/Users/m.wehrens/Data_UVA/2025_10_hypocotyl-root-length/SEGMENTATION/202602/segfiles/20250520/20250520_OY03.npz"

    # Load input. Labels outside the plate area (`mask_rect`) are discarded
    # first, so the plant selection, the output table, the overview plot and
    # the tracking anchors all see the same mask.
    img_mask, crop_offset = pl_prep.load_segfile_labels(
        segfile_path=curr_file.fullpath,
        apply_rect=config_pipeline.apply_mask_rect)
        # plt.imshow(img_mask)

    # Do the actual work
    img_mask_clean, current_sample_all_plants = \
        analyze_labels(img_mask=img_mask, 
                       config_pipeline=config_pipeline)

    # Bring this file's anchors up to date, and find the anchor of each plant
    tracking_changed = False
    anchor_per_region = {}
    if df_tracking is not None:
        df_tracking, tracking_changed = pl_track.update_file_anchors(
            df_tracking=df_tracking,
            file_row=file_row,
            img_mask_clean=img_mask_clean,
            crop_offset=crop_offset,
            max_link_distance=config_pipeline.max_link_distance)
        anchor_per_region = pl_track.get_anchor_per_region(
            df_tracking=df_tracking,
            file_row=file_row,
            region_labels=pl_track.get_region_labels(img_mask_clean),
            crop_offset=crop_offset)
    list_anchors = [anchor_per_region.get(plant.region_label)
                    for plant in current_sample_all_plants]

    # preparing output
    output_dir_plot = os.path.join(curr_file.outputdir, 'lenplots/', curr_file.subdir)
    os.makedirs(output_dir_plot, exist_ok=True)
    output_dir_data = os.path.join(curr_file.outputdir, 'data/', curr_file.subdir)
    os.makedirs(output_dir_data, exist_ok=True)
        
    # Now plot the result
    fig, ax = \
        pl_len.plot_all_plants_projected(
                sample_image = img_mask,
                plant_results = current_sample_all_plants)
    # and save
    fig.savefig(
        os.path.join(
            output_dir_plot, curr_file.filebasename + "_all-plants-projected.pdf"
        ),
        dpi = config_pipeline.dpi_plots
    )
    plt.close(fig)
    
    # moreover, save the data to a .csv file
    # (cols: plant index and root + shoot lengths)
    df_out = pd.DataFrame({
        "sample_identifier": curr_file.filebasename,
        "subdir": curr_file.subdir,
        "plant_index": np.arange(len(current_sample_all_plants)),
        "root_length_pixels": [plant.root.length_pixels for plant in current_sample_all_plants],
        "root_length_mm": [plant.root.length_mm for plant in current_sample_all_plants],
        "shoot_length_pixels": [plant.shoot.length_pixels for plant in current_sample_all_plants],
        "shoot_length_mm": [plant.shoot.length_mm for plant in current_sample_all_plants],
        # QC: which plants needed their mask bridged, and which fell back to
        # analyzing root and shoot separately
        "dilation_radius_used": [plant.dilation_radius_used for plant in current_sample_all_plants],
        "nosharedskeleton_flag": [plant.nosharedskeleton_flag for plant in current_sample_all_plants],
        # QC: a tissue skeleton falling apart in multiple parts means only one
        # of those parts got measured (happens when root and shoot overlap)
        "root_skeleton_parts": [len(plant.root.start_labels) for plant in current_sample_all_plants],
        "shoot_skeleton_parts": [len(plant.shoot.start_labels) for plant in current_sample_all_plants],
        # tracking over time: the plate, the time, and which plant this is
        # (anchor in original-image coordinates; NaN when the file isn't tracked)
        "plate_id": None if file_row is None else file_row['plate_id'],
        "timepoint_hours": None if file_row is None else file_row['timepoint_hours'],
        "track_id": [np.nan if anchor is None else anchor['track_id'] for anchor in list_anchors],
        "anchor_row": [np.nan if anchor is None else anchor['row'] for anchor in list_anchors],
        "anchor_col": [np.nan if anchor is None else anchor['col'] for anchor in list_anchors],
    })
    output_filename = curr_file.filebasename + "_lengths.tsv"
    df_out.to_csv(
        os.path.join(output_dir_data, output_filename), 
        index=False, sep="\t"
        )

    return df_tracking, tracking_changed
        
# %% runners

def analyze_all_plates(df_filelist, output_dir, config_pipeline=None):
    
    if config_pipeline is None:
        config_pipeline = ConfigPipeline()

    # The tracking table lives in the root folder of the segfiles
    dir_segfiles = df_filelist.loc[0, 'basedir']
    df_tracking = None
    if config_pipeline.track_plants:
        df_tracking = pl_track.load_tracking_table(dir_segfiles)

    time_taken = []
    for file_idx in range(len(df_filelist)):
        # file_idx = 5
        # file_idx = 0
        # file_idx = 37
        # file_idx = 462
        
        # Get current time
        start_time = time.time()
        
        # get file info
        basedir, subdir, filename = \
            df_filelist.loc[file_idx,['basedir', 'subdir', 'filename']]
        curr_file = pl_flist.fileinfo(basedir, subdir, filename, output_dir)
        
        print("========================================================")
        print(f"Processing file {file_idx+1}/{len(df_filelist)}: {curr_file.fullpath}")
        
        # Earlier timepoints of this plate need anchors before this one can link
        file_row = df_filelist.loc[file_idx]
        do_tracking = config_pipeline.track_plants and pl_track.is_tracked(file_row)
        earlier_changed = False
        if do_tracking:
            df_tracking, earlier_changed = pl_track.update_earlier_timepoints(
                df_filelist=df_filelist,
                file_idx=file_idx,
                df_tracking=df_tracking,
                config_pipeline=config_pipeline)

        # Analyze the plate
        df_tracking_plate, tracking_changed = analyze_plate(
            curr_file=curr_file, 
            config_pipeline=config_pipeline,
            file_row=file_row,
            df_tracking=df_tracking if do_tracking else None)

        # Store anchors as soon as they changed, so an interrupted run keeps them
        if do_tracking:
            df_tracking = df_tracking_plate
            if earlier_changed or tracking_changed:
                pl_track.save_tracking_table(df_tracking, dir_segfiles)
        
        # record end time
        end_time = time.time(); time_taken.append(end_time - start_time)
        print("Time taken for this file: {:.2f} seconds".format(end_time - start_time),
              "\nAverage time: {:.2f} seconds".format(np.mean(time_taken)))
        
def generate_df_all(df_filelist, datadir):
    """Loop over all files, load dataframes, merge them"""
    
    list_dfs = []
    for file_idx in range(len(df_filelist)):
        # file_idx = 0
        
        # get current file info
        basedir, subdir, filename = \
            df_filelist.loc[file_idx, ['basedir', 'subdir', 'filename']]
        curr_file = pl_flist.fileinfo(basedir, subdir, filename, datadir)
        # specific info to load
        filename_data = curr_file.filebasename + "_lengths.tsv"
        filepath = os.path.join(
            curr_file.outputdir, 'data/', curr_file.subdir, filename_data)
        
        # load it (plate_id is a name like '0033', so keep it a string)
        df = pd.read_csv(filepath, sep="\t", dtype={'plate_id': str})
        df.insert(0, "sample_index", file_idx)
        list_dfs.append(df)

    df_all = pd.concat(list_dfs, ignore_index=True)
    
    # save df_all to main outputdir
    df_all.to_excel(os.path.join(datadir, "all_samples_lengths.xlsx"))
    
    return df_all
    
    
    