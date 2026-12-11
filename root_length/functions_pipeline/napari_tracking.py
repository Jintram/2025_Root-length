"""
Show and correct the plant tracking in the napari editor.

Written by Claude Opus 5.5.

This file's anchors are drawn as circles, the last known anchors of the plate's
earlier timepoints as crosses (moved along with the plate), with a line from
each circle to the cross of the same track. Pressing 'c' over a circle and then
'c' over a cross gives that plant the cross's track_id.

Lives apart from `edit_segfiles` (like `napari_analysis`), so that module only
docks what `TrackingOverlay.attach` hands it; the tracking logic itself is in
`tracking`, which has no napari in it.
"""

################################################################################
# %% libraries

import numpy as np

from magicgui import magicgui

import root_length.functions_pipeline.tracking as pl_track
    # import importlib; importlib.reload(pl_track)


################################################################################
# %% the overlay layers

# Rebuilt on every change; named, so they can be found and toggled in the layer list
LAYER_NAME_CURRENT = 'tracking: current'
LAYER_NAME_PREVIOUS = 'tracking: previous'
LAYER_NAME_LINKS = 'tracking: links'
LAYER_NAMES = (LAYER_NAME_LINKS, LAYER_NAME_PREVIOUS, LAYER_NAME_CURRENT)

# Display sizes, in image pixels
CIRCLE_DIAMETER = 30
CROSS_SIZE = 18
# how close to a circle or cross 'c' must be pressed for it to count
PICK_RADIUS = 40

COLOR_CURRENT = 'yellow'
COLOR_SELECTED = 'red'
COLOR_PREVIOUS = 'cyan'


def get_nearest(positions, position_cursor):
    """Index of the position nearest to the cursor, or None if none is within PICK_RADIUS."""

    if len(positions) == 0:
        return None

    distances = np.linalg.norm(positions - position_cursor, axis=1)
    idx_nearest = int(np.argmin(distances))

    return idx_nearest if distances[idx_nearest] <= PICK_RADIUS else None


################################################################################
# %% tracking state of one file in the editor

class TrackingOverlay:
    """
    The tracking table while one file is open, its layers, and the 'c' action.

    A class because the 'c' action spans two key presses and the layers must be
    redrawn from several places (opening, preview, re-link, save); all state is
    plain python, so it can still be read after the viewer is closed.

    Coordinates: the table holds original-image coordinates, the viewer shows
    the segfile, so `crop_offset` is taken off for drawing and picking.
    """

    def __init__(self, df_tracking, file_row, crop_offset, dir_segfiles,
                 max_link_distance):
        self.df_tracking = df_tracking
        self.file_row = file_row
        self.crop_offset = crop_offset
        self.dir_segfiles = dir_segfiles
        self.max_link_distance = max_link_distance
        # set by `attach`
        self.viewer = None
        self.get_labels_clean = None
        # table index of the circle picked by the first 'c', or None
        self.idx_selected = None

    def update_anchors(self, img_mask_clean, relink_all=False):
        """Check this file's anchors against a mask (no drawing; also usable after closing)."""
        self.df_tracking, _ = pl_track.update_file_anchors(
            df_tracking=self.df_tracking,
            file_row=self.file_row,
            img_mask_clean=img_mask_clean,
            crop_offset=self.crop_offset,
            max_link_distance=self.max_link_distance,
            relink_all=relink_all)

    def save(self):
        """Write the tracking table to disk."""
        pl_track.save_tracking_table(self.df_tracking, self.dir_segfiles)

    def attach(self, viewer, get_labels_clean):
        """
        Draw the layers in `viewer` and return the widgets for the caller to dock.

        `get_labels_clean` is called without arguments and should hand back the
        cleaned labels as they are on screen, as the analysis would see them.
        """
        self.viewer = viewer
        self.get_labels_clean = get_labels_clean
        self.draw()

        @magicgui(call_button="Re-link this timepoint")
        def relink_widget():
            print("  Re-linking all plants of this timepoint (manual links are lost).")
            self.refresh(relink_all=True)

        return [relink_widget]

    def refresh(self, relink_all=False):
        """Check the anchors against the labels on screen, and redraw."""
        self.update_anchors(self.get_labels_clean(), relink_all=relink_all)
        self.idx_selected = None
        self.draw()

    def draw(self):
        """Replace the tracking layers, keeping whether the user had hidden them."""

        # This file's anchors and the earlier ones, in viewer coordinates
        df_file = self.df_tracking[pl_track.select_file_rows(self.df_tracking, self.file_row)]
        df_previous, _ = pl_track.get_previous_anchors(self.df_tracking, self.file_row)
        positions_current = df_file[['row', 'col']].to_numpy(dtype=float) - self.crop_offset
        positions_previous = df_previous[['row', 'col']].to_numpy(dtype=float) - self.crop_offset

        # A line from the edge of each circle to the cross of the same track
        list_lines = []
        track_ids_previous = df_previous['track_id'].to_numpy()
        for track_id, position in zip(df_file['track_id'], positions_current):
            if track_id not in track_ids_previous:
                continue
            position_previous = positions_previous[track_ids_previous == track_id][0]
            distance = np.linalg.norm(position_previous - position)
            if distance > CIRCLE_DIAMETER / 2:
                position_edge = (position + (position_previous - position)
                                 * (CIRCLE_DIAMETER / 2) / distance)
                list_lines.append(np.array([position_edge, position_previous]))

        # The circle picked by a first 'c' stands out
        list_colors = [COLOR_SELECTED if idx == self.idx_selected else COLOR_CURRENT
                       for idx in df_file.index]

        # Remember the layer-list state, then rebuild
        visible_before = {name: self.viewer.layers[name].visible
                          for name in LAYER_NAMES if name in self.viewer.layers}
        active_before = self.viewer.layers.selection.active
        for name in LAYER_NAMES:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

        # Lines, crosses, circles (in that order, so circles are on top)
        links_layer = self.viewer.add_shapes(
            list_lines, shape_type='line', name=LAYER_NAME_LINKS,
            edge_color=COLOR_PREVIOUS, edge_width=2)
        previous_layer = self.viewer.add_points(
            positions_previous, name=LAYER_NAME_PREVIOUS,
            symbol='cross', size=CROSS_SIZE, border_width=0,
            face_color=COLOR_PREVIOUS,
            features={'track_id': track_ids_previous},
            text={'string': '{track_id}', 'size': 8, 'color': COLOR_PREVIOUS,
                  'anchor': 'lower_right'})
        current_layer = self.viewer.add_points(
            positions_current, name=LAYER_NAME_CURRENT,
            symbol='ring', size=CIRCLE_DIAMETER, border_width=0,
            face_color=list_colors if list_colors else COLOR_CURRENT,
            features={'track_id': df_file['track_id'].to_numpy()},
            text={'string': '{track_id}', 'size': 10, 'color': COLOR_CURRENT,
                  'anchor': 'upper_left', 'translation': [-CIRCLE_DIAMETER / 2, 0]})

        # Not editable, visible as the user left them, and painting stays on the labels
        for layer in (links_layer, previous_layer, current_layer):
            layer.editable = False
            layer.visible = visible_before.get(layer.name, True)
        if active_before is not None:
            self.viewer.layers.selection.active = active_before

    def link_at_cursor(self):
        """
        The 'c' key: first press picks a circle, second press links it.

        The second press gives the picked plant the track of the nearest cross;
        away from any cross it becomes a new plant. If another plant of this
        file had that track, the two swap. Uses the cursor position as is: the
        circles and crosses share the labels' coordinates, so the image-shift
        slider (which `_at_mouse` in the editor corrects for) doesn't apply.
        """
        position_cursor = np.array(self.viewer.cursor.position[-2:])
        df_file = self.df_tracking[pl_track.select_file_rows(self.df_tracking, self.file_row)]

        # First press: pick the circle under the mouse
        if self.idx_selected is None:
            positions_current = df_file[['row', 'col']].to_numpy(dtype=float) - self.crop_offset
            idx_nearest = get_nearest(positions_current, position_cursor)
            if idx_nearest is None:
                print("  [c] No plant circle near the mouse.")
            else:
                self.idx_selected = df_file.index[idx_nearest]
                print(f"  [c] Picked plant {self.df_tracking.loc[self.idx_selected, 'track_id']}; "
                      "now press [c] over the cross it belongs to.")
            self.draw()
            return

        # Second press: the track of the cross under the mouse, or a new one
        df_previous, _ = pl_track.get_previous_anchors(self.df_tracking, self.file_row)
        positions_previous = df_previous[['row', 'col']].to_numpy(dtype=float) - self.crop_offset
        idx_nearest = get_nearest(positions_previous, position_cursor)
        if idx_nearest is None:
            track_id_new = pl_track.get_new_track_id(self.df_tracking, self.file_row['plate_id'])
        else:
            track_id_new = int(df_previous['track_id'].iloc[idx_nearest])

        # Relink (swapping with whoever had that track here)
        print(f"  [c] Plant {self.df_tracking.loc[self.idx_selected, 'track_id']} "
              f"-> {track_id_new}" + (" (new plant)." if idx_nearest is None else "."))
        self.df_tracking = pl_track.set_track_id(
            df_tracking=self.df_tracking,
            file_row=self.file_row,
            idx_anchor=self.idx_selected,
            track_id_new=track_id_new)
        self.idx_selected = None
        self.draw()
