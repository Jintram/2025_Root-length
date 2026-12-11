
################################################################################
# %% 

import glob
import os
import shutil
import pandas as pd
import re

from dataclasses import dataclass

################################################################################
# %% 

@dataclass
class fileinfo:
        basedir: str
        subdir:  str
        filename: str
        outputdir: str | None = None
        file_idx: int | None = None # optional, for display
        @property
        def fullpath(self) -> str:
            return os.path.join(self.basedir, self.subdir, self.filename)
        @property
        def filebasename(self) -> str:
            return self.filename.replace("_seg.npz","").replace("_seg.npy","")

# Filenames of time series start with `plate-<4 digits>_t-<3 digits days>-<2 digits hours>_`
FILENAME_PATTERN_PLATE_TIME = r'plate-(\d{4})_t-(\d{3})-(\d{2})_'

def parse_plate_and_timepoint(filename):
    """(plate_id, timepoint_hours) from a filename, or (None, None) if it doesn't follow the convention."""

    # Only the start of the name is looked at, the rest is free
    hit = re.match(FILENAME_PATTERN_PLATE_TIME, filename)
    if hit is None:
        return None, None

    # The plate ID stays a string (it is a name, '0033'), the time becomes hours
    plate_id = hit.group(1)
    timepoint_hours = int(hit.group(2)) * 24 + int(hit.group(3))

    return plate_id, timepoint_hours


def backup_if_needed(filepath):
    """
    Create a backup of the file if it hasn't been backed up before.
    
    The backup is saved as <filepath>.bak. If the backup already exists,
    this function does nothing (ie only the very first version is kept).
    """
    
    backup_path = filepath + '.bak'
    if not os.path.exists(backup_path):
        shutil.copy2(filepath, backup_path)
        print(f"  Backup created: {backup_path}")
    else:
        print(f"  Backup already exists: {backup_path}")


def gen_metadatafile_segfiles(
        directory_inputfiles,
        directory_outputfiles=None,
        file_formats=['.npz']):
    """
    Generate dataframe with list of files to analyze.
    
    Given a folder, generate an excel file with column 'filename' with all image files
    from a given directory and its subdirectories.
    """
    
    # make output directory
    if directory_outputfiles is not None:
        os.makedirs(directory_outputfiles, exist_ok=True)
    
    # find all image files
    # all_paths = glob.glob(os.path.join(directory_inputfiles, '**', f'*[{"|".join(file_formats)}]'))
    all_paths = []
    for ext in file_formats:
        all_paths.extend(glob.glob(os.path.join(directory_inputfiles,f'**/*{ext}'), recursive=True))
        
    # Now get the subdirs and filenames
    all_subdirs = [
        os.path.relpath(os.path.dirname(current_path), directory_inputfiles)
            for current_path in all_paths
        ]
    all_filenames = [
        os.path.basename(current_path) 
            for current_path in all_paths
        ]
                        
    # Now convert this to a table, with one row per file
    nr_of_rows = len(all_filenames)
    df_filelist = pd.DataFrame({
            'basedir': nr_of_rows * [directory_inputfiles],
            'subdir': all_subdirs,
            'filename': all_filenames
            })
    
    # Sort by filename (convenient as files will be edited by user in this order)
    df_filelist = df_filelist.sort_values('filename', ignore_index=True)

    # Plate and timepoint, for tracking plants over time (None if not in the name)
    list_plate_time = [parse_plate_and_timepoint(f) for f in df_filelist['filename']]
    df_filelist['plate_id'] = [plate_id for plate_id, _ in list_plate_time]
    df_filelist['timepoint_hours'] = pd.array(
        [timepoint for _, timepoint in list_plate_time], dtype='Int64')
    nr_untracked = df_filelist['plate_id'].isna().sum()
    if nr_untracked > 0:
        print(f"Note: {nr_untracked} of {nr_of_rows} filenames don't start with "
              "'plate-<4 digits>_t-<3 digits>-<2 digits>_'; plants in those "
              "files are not tracked over time.")
        
    # now save the metadata file
    if directory_outputfiles is not None:
        metadata_toseg_filepath = os.path.join(directory_outputfiles, 'metadata_segfiles_toanalyze_autogen.xlsx')
        df_filelist.to_excel(metadata_toseg_filepath, index=False)
    else:
        metadata_toseg_filepath = None
    
    return df_filelist, metadata_toseg_filepath

# %%
