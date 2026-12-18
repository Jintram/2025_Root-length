"""
Follow plants over the timepoints of a plate, via one anchor point per plant.

Written by Claude Opus 5.5.

Every plant (a connected region of the cleaned mask, numbered the way
`preprocessing.find_individual_plants` numbers them) gets one anchor: the
middle of its root/shoot junction, or the middle of the whole plant when it has
no junction (yet). Anchors are linked to those of earlier timepoints of the same
plate, which gives each plant a `track_id` that stays the same over time.

Anchors live in one table for the whole dataset, `plant_tracking.csv` in the
root folder of the segfiles, one row per anchor. Coordinates there are in the
*original image* (the `prepr_info` crop added back), so timepoints that were
cropped differently compare directly; only looking an anchor up in a mask
needs the crop offset taken off again.

Rules the functions below keep to:
- a track_id is one physical plant, for all timepoints of a plate; a plant
  that matches nothing gets a new ID, never one used anywhere in the plate
- each plant region holds exactly one anchor; stored anchors that break this
  (after editing the mask) are dropped and only those plants are re-anchored,
  so manual link corrections of the other plants survive
- stored anchors of a timepoint are only checked against the mask when that
  timepoint itself is opened or analyzed; nothing cascades to other timepoints
"""

################################################################################
# %% libraries

import os

import numpy as np
import pandas as pd
import skimage as sk
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import root_length.functions_files.filelisting as pl_flist
    # import importlib; importlib.reload(pl_flist)
import root_length.functions_pipeline.preprocessing as pl_prep
    # import importlib; importlib.reload(pl_prep)
import root_length.functions_pipeline.determine_length as pl_len
    # import importlib; importlib.reload(pl_len)


################################################################################
# %% the tracking table

TRACKING_FILENAME = 'plant_tracking.csv'

# One row per anchor; row/col in original-image coordinates
TRACKING_DTYPES = {
    'subdir': str,
    'filename': str,
    'plate_id': str,
    'timepoint_hours': int,
    'row': int,
    'col': int,
    'track_id': int,
}


def load_tracking_table(dir_segfiles):
    """The tracking table of a dataset, or an empty one if there is none yet."""

    path_tracking = os.path.join(dir_segfiles, TRACKING_FILENAME)
    if os.path.exists(path_tracking):
        df_tracking = pd.read_csv(path_tracking, dtype=TRACKING_DTYPES)
    else:
        df_tracking = pd.DataFrame(columns=list(TRACKING_DTYPES)).astype(TRACKING_DTYPES)

    return df_tracking


def save_tracking_table(df_tracking, dir_segfiles):
    """Write the tracking table, sorted per plate and timepoint (backup on first overwrite)."""

    # Keep the very first version, as is done for the segfiles
    path_tracking = os.path.join(dir_segfiles, TRACKING_FILENAME)
    if os.path.exists(path_tracking):
        pl_flist.backup_if_needed(path_tracking)

    # Sorted, so the file reads as one block per plant track when opened by hand
    df_sorted = df_tracking.sort_values(['plate_id', 'timepoint_hours', 'track_id'],
                                        ignore_index=True)
    df_sorted.to_csv(path_tracking, index=False)
    print(f"  Saved tracking table: {path_tracking}")


def is_tracked(file_row):
    """Whether a file (a row of df_filelist) has a plate and timepoint in its name."""
    return pd.notna(file_row['plate_id'])


def select_file_rows(df_tracking, file_row):
    """Boolean selection of the tracking-table rows that belong to this file."""

    is_file = ((df_tracking['subdir'] == file_row['subdir'])
               & (df_tracking['filename'] == file_row['filename']))

    return is_file


def get_new_track_id(df_tracking, plate_id):
    """A track_id not used anywhere in this plate, at any timepoint."""

    track_ids_plate = df_tracking.loc[df_tracking['plate_id'] == plate_id, 'track_id']
    track_id_new = int(track_ids_plate.max()) + 1 if len(track_ids_plate) > 0 else 1

    return track_id_new


################################################################################
# %% anchors from a mask

def get_region_labels(img_mask_clean):
    """
    Number the plant regions exactly as `find_individual_plants` does.

    Kept as a function of its own because that equality is what lets an anchor
    be matched to a measured plant (`PlantSample.region_label`).
    """
    region_labels = sk.measure.label(img_mask_clean > 0)
    return region_labels


def get_middle_pixel(pixel_rows, pixel_cols):
    """
    Middle row of a set of pixels, then the middle column within that row.

    Takes the middle *element* rather than the median, which averages the two
    middle values for an even count: a row can cross the plant twice (curled
    root, hooked shoot), and that average could then lie in the gap between.
    So the result is always one of the given pixels.
    """
    # Plants are taller than wide, so pick the row first
    rows_sorted = np.sort(pixel_rows)
    row_middle = rows_sorted[len(rows_sorted) // 2]

    # Then the middle pixel within that row
    cols_in_row = np.sort(pixel_cols[pixel_rows == row_middle])
    col_middle = cols_in_row[len(cols_in_row) // 2]

    return int(row_middle), int(col_middle)


def get_anchor_points(img_mask_clean):
    """
    One anchor per plant region, in segfile coordinates.

    The anchor is the middle of the root pixels that touch the shoot, or the
    middle of the whole region when there is no such junction (e.g. a seed
    only). Returns `(region_labels, anchor_per_region)`, the latter a dict
    region label -> (row, col).
    """
    # Number the plants
    region_labels = get_region_labels(img_mask_clean)

    # Junction pixels of all plants at once (cheaper than per plant)
    mask_shoot = img_mask_clean == pl_len.TISSUE_IDS['shoot']
    mask_root = img_mask_clean == pl_len.TISSUE_IDS['root']
    mask_junction = mask_root & binary_dilation(mask_shoot)
        # plt.imshow(mask_junction)

    # Per plant: the junction pixels if there are any, all its pixels otherwise
    anchor_per_region = {}
    for rprop in sk.measure.regionprops(region_labels):
        pixel_rows, pixel_cols = rprop.coords[:, 0], rprop.coords[:, 1]
        is_junction = mask_junction[pixel_rows, pixel_cols]
        if is_junction.any():
            anchor_per_region[rprop.label] = get_middle_pixel(
                pixel_rows[is_junction], pixel_cols[is_junction])
        else:
            anchor_per_region[rprop.label] = get_middle_pixel(pixel_rows, pixel_cols)

    return region_labels, anchor_per_region


def get_region_of_anchors(df_anchors, region_labels, crop_offset):
    """Plant region (0 = background) that each anchor of one file lies in."""

    positions_segfile = df_anchors[['row', 'col']].to_numpy(dtype=int) - crop_offset
    region_of_anchor = region_labels[positions_segfile[:, 0], positions_segfile[:, 1]]

    return region_of_anchor


def get_anchor_per_region(df_tracking, file_row, region_labels, crop_offset):
    """The tracking-table row of the anchor inside each plant region, as a dict."""

    df_file = df_tracking[select_file_rows(df_tracking, file_row)]
    region_of_anchor = get_region_of_anchors(df_file, region_labels, crop_offset)
    anchor_per_region = {region: anchor for region, (_, anchor)
                         in zip(region_of_anchor, df_file.iterrows()) if region > 0}

    return anchor_per_region


################################################################################
# %% linking to earlier timepoints

def get_last_known_anchors(df_tracking, file_row):
    """
    Last known anchor of every track of this plate, before this timepoint.

    "Last known" rather than "at the previous timepoint", so a plant that was
    missing once (e.g. badly segmented) can pick up its old ID again.
    """
    is_earlier = ((df_tracking['plate_id'] == file_row['plate_id'])
                  & (df_tracking['timepoint_hours'] < file_row['timepoint_hours']))
    df_last = (df_tracking[is_earlier]
               .sort_values('timepoint_hours')
               .groupby('track_id').tail(1))

    return df_last


def estimate_plate_shift(positions_prev, positions_curr):
    """
    How far the plate moved between two sets of anchors, as (drow, dcol).

    Pairs up the anchors without any distance limit, which is right for most
    plants even when the plate moved a lot, and takes the median displacement,
    which the few wrong pairs (new or lost plants) don't affect.
    """
    if (len(positions_prev) == 0) or (len(positions_curr) == 0):
        return np.zeros(2)

    matrix_distance = cdist(positions_prev, positions_curr)
    idx_prev, idx_curr = linear_sum_assignment(matrix_distance)
    plate_shift = np.median(positions_curr[idx_curr] - positions_prev[idx_prev], axis=0)

    return plate_shift


def match_anchors(positions_prev, positions_curr, max_link_distance):
    """
    For each current anchor, the index of the previous anchor it continues, or -1.

    One-to-one: no two current plants can claim the same previous one. Pairs
    farther apart than `max_link_distance` are not allowed to match.
    """
    idx_match = np.full(len(positions_curr), -1)
    if (len(positions_prev) == 0) or (len(positions_curr) == 0):
        return idx_match

    # Too-distant pairs get a prohibitive cost, so they don't steer the matching
    matrix_distance = cdist(positions_prev, positions_curr)
    matrix_cost = np.where(matrix_distance > max_link_distance, 1e9, matrix_distance)
    idx_prev, idx_curr = linear_sum_assignment(matrix_cost)

    # Keep only the pairs that are really close enough
    is_close = matrix_distance[idx_prev, idx_curr] <= max_link_distance
    idx_match[idx_curr[is_close]] = idx_prev[is_close]

    return idx_match


def get_previous_anchors(df_tracking, file_row):
    """
    Last known anchors before this file, moved along with the plate.

    For display in the editor: shifted by the estimated plate movement, so the
    crosses land on the plants rather than wherever the plate used to be.
    """
    # Earlier anchors, and those of this file to compare with
    df_last = get_last_known_anchors(df_tracking, file_row)
    df_file = df_tracking[select_file_rows(df_tracking, file_row)]
    plate_shift = estimate_plate_shift(df_last[['row', 'col']].to_numpy(),
                                       df_file[['row', 'col']].to_numpy())

    # Shifted copy
    df_previous = df_last.assign(row=df_last['row'] + plate_shift[0],
                                 col=df_last['col'] + plate_shift[1])

    return df_previous, plate_shift


################################################################################
# %% keeping the anchors of one file up to date

def update_file_anchors(df_tracking, file_row, img_mask_clean, crop_offset,
                        max_link_distance, relink_all=False):
    """
    Check this file's stored anchors against its mask, and fill in what's missing.

    Stored anchors that are the only one inside their plant are kept as they
    are (including manual corrections). Anchors in background or sharing a
    plant are dropped, and each plant left without an anchor gets a new one,
    linked to the last known anchors of the plate or else given a new ID.
    `relink_all` discards this file's stored anchors first, so all of them are
    linked anew.

    Returns `(df_tracking, changed)`.
    """
    # The plants of this file, each with a candidate anchor
    region_labels, anchor_per_region = get_anchor_points(img_mask_clean)

    # This file's stored anchors (none, if they are to be redone)
    is_file = select_file_rows(df_tracking, file_row)
    df_file = df_tracking[is_file]
    if relink_all:
        df_file = df_file.iloc[0:0]

    # Keep the anchors that are alone inside a plant
    region_of_anchor = get_region_of_anchors(df_file, region_labels, crop_offset)
    anchors_per_region = np.bincount(region_of_anchor, minlength=region_labels.max() + 1)
    is_kept = (region_of_anchor > 0) & (anchors_per_region[region_of_anchor] == 1)
    df_kept = df_file[is_kept]

    # Plants without a (valid) anchor; nothing to do if there are none
    regions_kept = set(region_of_anchor[is_kept])
    list_regions_new = [region for region in anchor_per_region
                        if region not in regions_kept]
    if (not relink_all) and is_kept.all() and (len(list_regions_new) == 0):
        return df_tracking, False

    # New anchors in original-image coordinates, ordered left to right
    positions_new = (np.array([anchor_per_region[r] for r in list_regions_new],
                              dtype=int).reshape(-1, 2) + crop_offset)
    positions_new = positions_new[np.lexsort((positions_new[:, 0], positions_new[:, 1]))]

    # Correct for plate movement, judged on all plants of this file
    df_last = get_last_known_anchors(df_tracking, file_row)
    positions_prev = df_last[['row', 'col']].to_numpy()
    positions_curr = np.vstack([df_kept[['row', 'col']].to_numpy(), positions_new])
    plate_shift = estimate_plate_shift(positions_prev, positions_curr)

    # Link new anchors to tracks this file doesn't hold yet
    df_available = df_last[~df_last['track_id'].isin(df_kept['track_id'])]
    idx_match = match_anchors(df_available[['row', 'col']].to_numpy() + plate_shift,
                              positions_new, max_link_distance)

    # Matched anchors continue their track, the others start a new one
    # (IDs of this file's replaced anchors don't count as taken)
    df_ids_taken = pd.concat([df_tracking[~is_file], df_kept])
    list_track_ids = []
    track_id_new = get_new_track_id(df_ids_taken, file_row['plate_id'])
    for idx in idx_match:
        if idx >= 0:
            list_track_ids.append(int(df_available['track_id'].iloc[idx]))
        else:
            list_track_ids.append(track_id_new)
            track_id_new += 1

    # Put this file's rows back: the kept ones and the new ones
    df_new = pd.DataFrame({
        'subdir': file_row['subdir'],
        'filename': file_row['filename'],
        'plate_id': file_row['plate_id'],
        'timepoint_hours': int(file_row['timepoint_hours']),
        'row': positions_new[:, 0],
        'col': positions_new[:, 1],
        'track_id': list_track_ids,
    }).astype(TRACKING_DTYPES)
    df_tracking = pd.concat([df_tracking[~is_file], df_kept, df_new], ignore_index=True)

    print(f"  Tracking {file_row['filename']}: kept {len(df_kept)} anchors, "
          f"dropped {len(df_file) - len(df_kept)}, added {len(df_new)} "
          f"({(idx_match >= 0).sum()} linked to earlier timepoints, "
          f"plate shift {np.round(plate_shift).astype(int)}).")

    return df_tracking, True


def update_earlier_timepoints(df_filelist, file_idx, df_tracking, config_pipeline):
    """
    Generate anchors for the earlier timepoints of this file's plate that have none.

    Walks them in time order, so each one links to the one before. Earlier
    timepoints that do have anchors are used as they are: they get checked
    against their mask when that file itself is opened or analyzed.
    Returns `(df_tracking, changed)`.
    """
    # The earlier timepoints of this plate, in time order
    file_row = df_filelist.loc[file_idx]
    is_earlier = ((df_filelist['plate_id'] == file_row['plate_id'])
                  & (df_filelist['timepoint_hours'] < file_row['timepoint_hours']))
    df_earlier = df_filelist[is_earlier].sort_values('timepoint_hours')

    changed = False
    for _, earlier_row in df_earlier.iterrows():

        # Stored anchors are used as they are
        if select_file_rows(df_tracking, earlier_row).any():
            continue

        # Otherwise generate them from the mask, as the analysis would see it
        print(f"  Generating anchors for earlier timepoint {earlier_row['filename']}")
        path_segfile = os.path.join(earlier_row['basedir'], earlier_row['subdir'],
                                    earlier_row['filename'])
        img_mask, crop_offset = pl_prep.load_segfile_labels(
            segfile_path=path_segfile,
            apply_rect=config_pipeline.apply_mask_rect)
        df_tracking, _ = update_file_anchors(
            df_tracking=df_tracking,
            file_row=earlier_row,
            img_mask_clean=pl_prep.clean_mask(img_mask),
            crop_offset=crop_offset,
            max_link_distance=config_pipeline.max_link_distance)
        changed = True

    return df_tracking, changed


################################################################################
# %% manual corrections

def set_track_id(df_tracking, file_row, idx_anchor, track_id_new):
    """
    Give one anchor of this file another track_id.

    If another anchor of the same file already holds that ID, the two swap,
    which is also the fix for the most common error (two neighbours swapped)
    and keeps IDs unique within a timepoint. `idx_anchor` is the table index.
    """
    # Who has the requested ID in this file now
    track_id_old = df_tracking.loc[idx_anchor, 'track_id']
    is_holder = (select_file_rows(df_tracking, file_row)
                 & (df_tracking['track_id'] == track_id_new))

    # Swap
    df_tracking = df_tracking.copy()
    df_tracking.loc[is_holder, 'track_id'] = track_id_old
    df_tracking.loc[idx_anchor, 'track_id'] = track_id_new

    return df_tracking


def renumber_track_ids(df_tracking, plate_id):
    """
    Renumber the tracks of one plate 1..N, in all its timepoints at once.

    Ordered by the timepoint where a track first appears, then left to right
    there, so the first timepoint reads 1..N as when it was first numbered.
    Links and manual corrections are kept: only the numbers change.
    """
    # Each track's first anchor, in the order they should be numbered
    is_plate = df_tracking['plate_id'] == plate_id
    df_first = (df_tracking[is_plate]
                .sort_values(['timepoint_hours', 'col', 'row'])
                .drop_duplicates('track_id'))
    track_id_old_to_new = dict(zip(df_first['track_id'], range(1, len(df_first) + 1)))

    # Apply to every timepoint of the plate
    df_tracking = df_tracking.copy()
    df_tracking.loc[is_plate, 'track_id'] = (
        df_tracking.loc[is_plate, 'track_id'].map(track_id_old_to_new))

    return df_tracking
