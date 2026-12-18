"""
Date: 2026-12-11

Covers: root_length.functions_pipeline.tracking — get_middle_pixel,
get_anchor_points, update_file_anchors, estimate_plate_shift, match_anchors,
update_earlier_timepoints, set_track_id, renumber_track_ids,
load/save_tracking_table.

Assumed behaviour pinned down here:
- the fallback anchor of a curled (C-shaped) plant is a pixel of that plant
- when a row crosses a plant twice, the anchor is still a plant pixel
- a plant with root and shoot is anchored on its root, touching the shoot
- the first timepoint numbers its plants 1..N from left to right
- re-linking a file restarts its new IDs above the IDs still in use, not
  above its own replaced ones (added 2026-12-11, after IDs grew to 79+)
- a later timepoint links its plants to the earlier IDs, also after the
  plate moved by more than the link distance
- two close plants are matched one-to-one, never both to the same plant
- checking again without any change keeps the table as it is
- the check keeps a valid manually-set ID, and handles a removed, a split and
  a merged plant, re-anchoring only those
- a new ID is never one used anywhere in the plate, also at later timepoints
- a plant missing at one timepoint gets its old ID back afterwards
- set_track_id swaps when another plant of the file holds the requested ID
- renumbering makes a plate's IDs 1..N (first timepoint left to right, then
  newcomers), keeps the links between timepoints, and leaves other plates alone
- missing earlier timepoints are generated, in time order, from their segfiles
- the tracking table survives a save/load round trip, plate_id with its zeros
"""

import os

import numpy as np
import pandas as pd

import root_length.functions_pipeline.tracking as pl_track
from root_length.functions_pipeline.config import ConfigPipeline


################################################################################
# %% helpers

SHAPE = (200, 300)


def draw_plant(mask, top, left, shoot_height=20, root_height=40, width=3):
    """A straight seedling: shoot (1) above root (2)."""
    mask[top:top + shoot_height, left:left + width] = 1
    mask[top + shoot_height:top + shoot_height + root_height, left:left + width] = 2
    return mask


def plate_with_plants(list_lefts, top=50, shift=(0, 0), width=3):
    """A plate with one plant per given column, optionally shifted as a whole."""
    mask = np.zeros(SHAPE, dtype=np.uint8)
    for left in list_lefts:
        draw_plant(mask, top + shift[0], left + shift[1], width=width)
    return mask


def file_row(filename, timepoint_hours, plate_id='0033', subdir='.'):
    """A df_filelist row for one segfile."""
    return pd.Series({'basedir': '/unused', 'subdir': subdir, 'filename': filename,
                      'plate_id': plate_id, 'timepoint_hours': timepoint_hours})


def empty_table():
    return pd.DataFrame(columns=list(pl_track.TRACKING_DTYPES)).astype(
        pl_track.TRACKING_DTYPES)


def update(df_tracking, row, mask, offset=(0, 0), relink_all=False):
    df_tracking, _ = pl_track.update_file_anchors(
        df_tracking=df_tracking, file_row=row, img_mask_clean=mask,
        crop_offset=np.array(offset), max_link_distance=20, relink_all=relink_all)
    return df_tracking


def ids_by_column(df_tracking, row):
    """{column of the anchor: track_id} for one file."""
    df_file = df_tracking[pl_track.select_file_rows(df_tracking, row)]
    return dict(zip(df_file['col'], df_file['track_id']))


################################################################################
# %% anchors

def test_fallback_anchor_of_curled_plant_lies_on_it():
    """A C-shaped plant without junction gets an anchor that is one of its pixels."""
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[10:50, 10:13] = 2          # left bar of the C
    mask[10:13, 10:40] = 2          # top bar
    mask[47:50, 10:40] = 2          # bottom bar
    _, anchors = pl_track.get_anchor_points(mask)
    (row, col), = anchors.values()
    assert mask[row, col] > 0


def test_anchor_on_row_crossing_plant_twice_lies_on_it():
    """When the middle row crosses the plant twice, the anchor is still a plant pixel."""
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[10:50, 10:12] = 2          # two legs of a U, two pixels wide each,
    mask[10:50, 40:42] = 2          # so the middle row holds an even count
    mask[48:50, 10:42] = 2
    _, anchors = pl_track.get_anchor_points(mask)
    (row, col), = anchors.values()
    assert mask[row, col] > 0


def test_anchor_sits_at_the_root_shoot_junction():
    """A plant with root and shoot is anchored on its root, touching the shoot."""
    mask = draw_plant(np.zeros((100, 20), dtype=np.uint8), top=10, left=5)
    _, anchors = pl_track.get_anchor_points(mask)
    (row, col), = anchors.values()
    assert mask[row, col] == 2 and mask[row - 1, col] == 1


################################################################################
# %% linking

def test_first_timepoint_is_numbered_left_to_right():
    """The plants of the first timepoint get IDs 1..N in column order."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    df = update(empty_table(), row_t1, plate_with_plants([200, 40, 120]))
    ids = ids_by_column(df, row_t1)
    assert [ids[c] for c in sorted(ids)] == [1, 2, 3]


def test_relinking_the_only_timepoint_numbers_from_1_again():
    """Re-linking a file doesn't count its own replaced IDs as taken: it restarts at 1."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    df = update(empty_table(), row_t1, plate_with_plants([40, 120, 200]))
    df = update(df, row_t1, plate_with_plants([40, 120]), relink_all=True)
    ids = ids_by_column(df, row_t1)
    assert [ids[c] for c in sorted(ids)] == [1, 2]


def test_later_timepoint_links_despite_plate_shift():
    """IDs carry over to the next timepoint, also when the plate moved more than the link distance."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    row_t2 = file_row('plate-0033_t-002-00_a_seg.npz', 48)
    df = update(empty_table(), row_t1, plate_with_plants([40, 120, 200]))
    df = update(df, row_t2, plate_with_plants([40, 120, 200], shift=(25, 30)))
    ids_t1, ids_t2 = ids_by_column(df, row_t1), ids_by_column(df, row_t2)
    assert [ids_t2[c + 30] for c in sorted(ids_t1)] == [ids_t1[c] for c in sorted(ids_t1)]


def test_crop_offset_is_taken_into_account():
    """Timepoints cropped differently still link, as anchors are stored in original-image coordinates."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    row_t2 = file_row('plate-0033_t-002-00_a_seg.npz', 48)
    df = update(empty_table(), row_t1, plate_with_plants([40, 120, 200]))
    # same plate, but this image was cropped 10 columns further right
    df = update(df, row_t2, plate_with_plants([30, 110, 190]), offset=(0, 10))
    assert ids_by_column(df, row_t1) == ids_by_column(df, row_t2)


def test_close_plants_are_matched_one_to_one():
    """Two current plants never both claim the same previous plant."""
    positions_prev = np.array([[50, 50], [50, 70]])
    positions_curr = np.array([[50, 52], [50, 58]])
    idx_match = pl_track.match_anchors(positions_prev, positions_curr, 20)
    assert sorted(idx_match) == [0, 1]


def test_plate_shift_is_the_median_displacement():
    """The shift estimate ignores a single new plant."""
    positions_prev = np.array([[50, 50], [50, 100], [50, 150]])
    positions_curr = np.vstack([positions_prev + [5, 40], [[150, 10]]])
    assert np.allclose(pl_track.estimate_plate_shift(positions_prev, positions_curr), [5, 40])


################################################################################
# %% checking stored anchors

def test_checking_an_unchanged_file_changes_nothing():
    """A second check on the same mask reports no change and keeps the rows."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    mask = plate_with_plants([40, 120])
    df = update(empty_table(), row_t1, mask)
    df_again, changed = pl_track.update_file_anchors(df, row_t1, mask, np.array([0, 0]), 20)
    assert not changed and df_again.equals(df)


def test_check_keeps_valid_ids_and_fixes_only_broken_plants():
    """Removing, splitting and merging plants re-anchors those only; a manual ID elsewhere stays."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    df = update(empty_table(), row_t1, plate_with_plants([20, 60, 100, 140, 180]))
    # a manual correction: the plant at col ~181 becomes track 50
    idx_manual = df.index[df['col'] == 181][0]
    df = pl_track.set_track_id(df, row_t1, idx_manual, 50)

    # edit: remove the plant at 20, split the one at 60 (gap between shoot and
    # root), and merge those at 100 and 140 with a bridge
    mask = plate_with_plants([60, 100, 140, 180])
    mask[69:71, 60:63] = 0
    mask[90, 100:143] = 2
    df = update(df, row_t1, mask)

    df_file = df[pl_track.select_file_rows(df, row_t1)]
    region_labels = pl_track.get_region_labels(mask)
    regions = pl_track.get_region_of_anchors(df_file, region_labels, np.array([0, 0]))
    # one anchor per region, all inside a plant
    assert sorted(regions) == list(range(1, region_labels.max() + 1))
    # the untouched, manually corrected plant kept its ID
    assert 50 in set(df_file['track_id'])


def test_new_ids_never_reuse_ids_of_other_timepoints():
    """A new plant gets an ID above every ID of the plate, including later timepoints."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    row_t2 = file_row('plate-0033_t-002-00_a_seg.npz', 48)
    df = update(empty_table(), row_t2, plate_with_plants([40, 120, 200]))   # IDs 1-3
    df = update(df, row_t1, plate_with_plants([40]))
    assert set(ids_by_column(df, row_t1).values()) == {4}


def test_missing_plant_gets_its_old_id_back():
    """A plant absent at t2 is linked to its last known anchor at t3."""
    rows = [file_row(f'plate-0033_t-00{t}-00_a_seg.npz', 24 * t) for t in (1, 2, 3)]
    df = update(empty_table(), rows[0], plate_with_plants([40, 120]))
    df = update(df, rows[1], plate_with_plants([40]))
    df = update(df, rows[2], plate_with_plants([40, 120]))
    assert ids_by_column(df, rows[2]) == ids_by_column(df, rows[0])


def test_set_track_id_swaps_with_the_holder():
    """Asking for an ID another plant of the file holds swaps the two."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    df = update(empty_table(), row_t1, plate_with_plants([40, 120]))
    idx_left = df.index[df['col'] == 41][0]
    df = pl_track.set_track_id(df, row_t1, idx_left, 2)
    assert ids_by_column(df, row_t1) == {41: 2, 121: 1}


def test_renumbering_keeps_links_and_starts_at_1():
    """Renumbering gives 1..N in order of first appearance, links kept, other plates untouched."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    row_t2 = file_row('plate-0033_t-002-00_a_seg.npz', 48)
    row_other = file_row('plate-0099_t-001-00_a_seg.npz', 24, plate_id='0099')
    df = update(empty_table(), row_t1, plate_with_plants([40, 120]))
    df = update(df, row_t2, plate_with_plants([40, 120, 200]))
    df = update(df, row_other, plate_with_plants([40]))
    df.loc[df['plate_id'] == '0033', 'track_id'] += 78
    df = pl_track.renumber_track_ids(df, '0033')
    assert ids_by_column(df, row_t1) == {41: 1, 121: 2}
    assert ids_by_column(df, row_t2) == {41: 1, 121: 2, 201: 3}
    assert ids_by_column(df, row_other) == {41: 1}


################################################################################
# %% files

def test_earlier_timepoints_are_generated_from_their_segfiles(tmp_path):
    """Missing anchors of earlier timepoints are made from their segfiles, in time order."""
    list_names = ['plate-0033_t-001-00_a_seg.npz', 'plate-0033_t-002-00_a_seg.npz',
                  'plate-0033_t-003-00_a_seg.npz']
    for idx, name in enumerate(list_names):
        np.savez(tmp_path / name, prepr_info=None,
                 img_pred_lbls=plate_with_plants([40, 120], shift=(0, 3 * idx), width=5))
    df_filelist = pd.DataFrame({
        'basedir': str(tmp_path), 'subdir': '.', 'filename': list_names,
        'plate_id': '0033', 'timepoint_hours': pd.array([24, 48, 72], dtype='Int64')})

    config = ConfigPipeline(max_link_distance=20)
    df, changed = pl_track.update_earlier_timepoints(df_filelist, 2, empty_table(), config)

    assert changed
    assert set(df['filename']) == set(list_names[:2])
    # (plants are 5 wide and wider than clean_mask's minimum size, so they survive)
    assert ids_by_column(df, df_filelist.loc[0]) == {42: 1, 122: 2}
    assert ids_by_column(df, df_filelist.loc[1]) == {45: 1, 125: 2}


def test_tracking_table_round_trip(tmp_path):
    """Saving and loading keeps the rows, and plate_id keeps its leading zeros."""
    row_t1 = file_row('plate-0033_t-001-00_a_seg.npz', 24)
    df = update(empty_table(), row_t1, plate_with_plants([40, 120]))
    pl_track.save_tracking_table(df, str(tmp_path))
    df_loaded = pl_track.load_tracking_table(str(tmp_path))
    assert list(df_loaded['plate_id'].unique()) == ['0033']
    assert ids_by_column(df_loaded, row_t1) == ids_by_column(df, row_t1)

