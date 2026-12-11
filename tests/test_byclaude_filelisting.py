"""
Date: 2026-12-11

Covers: root_length.functions_files.filelisting — parse_plate_and_timepoint,
and the plate_id / timepoint_hours columns of gen_metadatafile_segfiles.

Assumed behaviour pinned down here:
- `plate-<4d>_t-<3d>-<2d>_` at the start gives plate_id (string, with its
  leading zeros) and timepoint_hours (days * 24 + hours)
- a name not following the convention, or having it later in the name, gives
  (None, None)
- gen_metadatafile_segfiles adds both columns, None/NA for untracked files
"""

import pandas as pd

import root_length.functions_files.filelisting as pl_flist


def test_valid_name_gives_plate_and_hours():
    """A name following the convention yields the plate ID and the time in hours."""
    assert pl_flist.parse_plate_and_timepoint(
        'plate-0033_t-001-04_20261117batch33_col0-MeOH-D2_seg.npz') == ('0033', 28)


def test_other_names_are_not_parsed():
    """Wrong widths, a missing underscore or the pattern later in the name give (None, None)."""
    for filename in ['plate-33_t-1_x.tif', 'plate-0033_t-001_x.tif',
                     'plate-0033_t-001-04.tif', 'x_plate-0033_t-001-04_y.tif']:
        assert pl_flist.parse_plate_and_timepoint(filename) == (None, None)


def test_filelist_gets_plate_and_time_columns(tmp_path):
    """The file list holds plate_id and timepoint_hours, empty for untracked files."""
    for name in ['plate-0033_t-002-00_a_seg.npz', 'other_seg.npz']:
        (tmp_path / name).write_bytes(b'')
    df, _ = pl_flist.gen_metadatafile_segfiles(str(tmp_path))
    df = df.set_index('filename')
    assert df.loc['plate-0033_t-002-00_a_seg.npz', 'plate_id'] == '0033'
    assert df.loc['plate-0033_t-002-00_a_seg.npz', 'timepoint_hours'] == 48
    assert pd.isna(df.loc['other_seg.npz', 'plate_id'])
    assert pd.isna(df.loc['other_seg.npz', 'timepoint_hours'])
