
################################################################################
# %%

import os

import numpy as np
from skimage import morphology
import root_length.custom_functions.remove_large_objects as pl_rmlarge
from skimage.measure import label, regionprops

from matplotlib import pyplot as plt
import root_length.functions_pipeline.utils as pl_utils

# %matplotlib inline
# %matplotlib qt


################################################################################
# %% rect helpers
#
# The plate area is stored in the segfiles as `mask_rect` = (r0, r1, c0, c1),
# ie 4 numbers, never as a raster mask; it lives in the same coordinate frame
# as `img_pred_lbls` (so already cropped by `prepr_info` where applicable).
# `normalize_rect` is the single entry point for reading one off disk or out of
# a napari shape, since both can hand us junk (0-d object arrays, out-of-bounds
# coordinates after dragging).

def normalize_rect(rect_raw, shape):
    """
    Turn a raw stored/drawn rect into a clean `(r0, r1, c0, c1)` int tuple.

    Handles the np.savez round-trip quirks (`array(None)`, 0-d arrays) and
    clamps to `shape`, which matters because a negative coordinate would not
    raise but silently wrap around when used to slice. Returns None if there is
    no rect, if it doesn't hold 4 numbers, or if it is empty after clamping.
    """
    # Unwrap the various shapes np.savez/np.load hands back
    if isinstance(rect_raw, np.ndarray) and rect_raw.ndim == 0:
        rect_raw = rect_raw.item()
    if rect_raw is None:
        return None
    values = np.asarray(rect_raw).ravel()
    if len(values) != 4:
        return None

    # Clamp into the image, then reject degenerate rects
    r0, r1, c0, c1 = (int(round(float(v))) for v in values)
    r0, r1 = max(0, r0), min(int(shape[0]), r1)
    c0, c1 = max(0, c0), min(int(shape[1]), c1)
    if (r0 >= r1) or (c0 >= c1):
        return None

    return (r0, r1, c0, c1)


def apply_mask_rect(mask, rect):
    """
    Keep only what's inside `rect=(r0,r1,c0,c1)`, returning a copy.

    A None rect (no plate area known) returns the mask unchanged.
    """
    if rect is None:
        return mask

    r0, r1, c0, c1 = rect
    out = np.zeros_like(mask)
    out[r0:r1, c0:c1] = mask[r0:r1, c0:c1]

    return out


def paste_inside_rect(edited, original, rect):
    """Put `edited`'s content inside `rect` back into complete `original`
    """
    if rect is None:
        return edited

    r0, r1, c0, c1 = rect
    out = original.copy()
    out[r0:r1, c0:c1] = edited[r0:r1, c0:c1]

    return out


def get_crop_offset(prepr_info_raw):
    """
    (row, col) of the segfile's top-left corner in the original image.

    `prepr_info_raw` is the stored `prepr_info` crop rect (r0, r1, c0, c1), or
    None/array(None) when the image was not cropped before segmenting.
    """
    # Unwrap the np.savez quirk (a 0-d object array holding None or a tuple)
    if isinstance(prepr_info_raw, np.ndarray) and prepr_info_raw.ndim == 0:
        prepr_info_raw = prepr_info_raw.item()

    if prepr_info_raw is None:
        crop_offset = np.array([0, 0])
    else:
        r0, _, c0, _ = np.asarray(prepr_info_raw).ravel()
        crop_offset = np.array([int(r0), int(c0)])

    return crop_offset


def load_segfile_labels(segfile_path, apply_rect):
    """
    Labels of a segfile as the analysis sees them, plus the segfile's crop offset.

    With `apply_rect`, labels outside the stored `mask_rect` are discarded
    (see `ConfigPipeline.apply_mask_rect`). Used both by `analyze_plate` and by
    `tracking`, so the plants that get anchors are the plants that get measured.
    """
    segfile_data = np.load(segfile_path, allow_pickle=True)
    img_mask = segfile_data['img_pred_lbls']
        # plt.imshow(img_mask)

    # Discard labels outside the plate area, if one was stored
    if apply_rect and ('mask_rect' in segfile_data.files):
        mask_rect = normalize_rect(segfile_data['mask_rect'], img_mask.shape)
        n_labeled_before = np.count_nonzero(img_mask)
        img_mask = apply_mask_rect(img_mask, mask_rect)
        print(f"Applied mask_rect {mask_rect}: dropped "
              f"{n_labeled_before - np.count_nonzero(img_mask)} labeled pixels.")

    # Where this segfile sits in the original image
    crop_offset = get_crop_offset(segfile_data.get('prepr_info'))

    return img_mask, crop_offset


def rect_to_mask(rect, shape):
    """
    Build a boolean mask of `shape` that's True inside `rect=(r0,r1,c0,c1)`.

    Not used by the pipeline itself (which slices rects directly, see
    `apply_mask_rect`); kept as a convenience for interactive work.
    """
    mask = np.zeros(shape, dtype=bool)
    r0, r1, c0, c1 = rect
    mask[r0:r1, c0:c1] = True
    return mask


################################################################################
# %%

def clean_mask(img_mask):
    
    # binary mask
    img_mask_binary = img_mask>0
    # plt.imshow(img_mask_binary)

    # Let's say a typical plant is ±400 pixels high, and 5 pixels wide. That's
    # 2000 px area;
    TYPICAL_PLANT_SIZE = 2000
    MIN_SIZE = TYPICAL_PLANT_SIZE/10
    MAX_SIZE = TYPICAL_PLANT_SIZE*10
    # remove small objects from the mask
    img_mask_cleaned = morphology.remove_small_objects(img_mask_binary, min_size=MIN_SIZE)
    # remove large objects from the mask
    img_mask_cleaned = pl_rmlarge.remove_large_objects(img_mask_cleaned, max_size=MAX_SIZE)
    # plt.imshow(img_mask_cleaned)

    # now clean the original mask with labels
    img_mask_new = img_mask.copy()
    img_mask_new[~img_mask_cleaned] = 0
    # plt.imshow(img_mask, cmap=cmap_plantclasses)
    
    return img_mask_new

################################################################################
# %% Look for valid bboxes

# Let's look for separate plants in this mask
# I will look for bounding boxes around the mask, and discard boxes that 
# have multiple root areas in it.

def plot_bboxes(img_mask, img_bboxes):
    
    plt.imshow(img_mask, cmap=pl_utils.cmap_plantclasses)
    
    for bbox in img_bboxes:
        minr, minc, maxr, maxc = bbox.bbox
        rect = plt.Rectangle((minc, minr), maxc - minc, maxr - minr,
                             edgecolor='red', facecolor='none')
        plt.gca().add_patch(rect)
    

def find_individual_plants(img_mask, 
                           min_count=5):    
    """
    Find plant regions in the mask, and nr of root regions in each plant.
    
    Returns a list of images that correspond to separately recognized plants,
    and in addition a corresponding list of individually recognized root
    areas within each plant. (Plants with multiple root areas are likely
    invalid segmentations.)
    
    This function doesn't throw out plants, but you can easily select
    individuals later based on img_mask_bbox_lblcount.
    
    Input parameters:
    - img_mask: the mask to analyze, with 0 = background, 1 = hypocotyl, 2 = root.
    - lbl_of_interest: the label in the mask that corresponds to the roots (or another
      class of interest.
    - min_count: the minimum area (in pixels) for a root to be counted as a 
      separate root.
      
    Output parameters:
    - list_img_isolatedplants: a list of images, each containing only one plant (with
    the rest of the image set to 0).
    - img_mask_bbox_lblcount: a list of counts of root areas for each plant.
    - img_mask_rprops: the regionprops for the simplified mask, which can be 
      used to plot bboxes later.
    
    Also return regionprops for the simplified mask.
    """
    # img_mask = img_mask_clean.copy(); lbl_of_interest=2; min_count = 5
    
    # plt.imshow(img_mask)
    
    nr_labels = np.max(img_mask)
    
    img_mask_simplified = img_mask>0
    img_mask_simplified_lbl = label(img_mask_simplified)
    img_mask_rprops = regionprops(img_mask_simplified_lbl)
    # plt.imshow(img_mask)
    
    # create bbox, remove other objects outside current object of interest
    # then count objects
    img_mask_bbox_lblcount = np.zeros([len(img_mask_rprops), nr_labels], dtype=int)
    list_img_isolatedplants = np.array([None]*len(img_mask_rprops))
    for CURRENT_LABEL in range(1, len(img_mask_rprops)+1):
        # CURRENT_LABEL = 1
        
        # get current box 
        current_bbox = img_mask_rprops[CURRENT_LABEL-1].bbox
        current_img_bbox = img_mask[current_bbox[0]:current_bbox[2],
                                    current_bbox[1]:current_bbox[3]].copy()
            # copy because otherwise will still be linked to original.. sigh..
        current_img_lbl_bbox = img_mask_simplified_lbl[
                                    current_bbox[0]:current_bbox[2],
                                    current_bbox[1]:current_bbox[3]].copy()
        
        # now remove the background from this bbox
        current_img_bbox[current_img_lbl_bbox != CURRENT_LABEL] = 0
            # plt.imshow(current_img_lbl_bbox != CURRENT_LABEL)
            # plt.imshow(current_img_bbox)
        
        # For each label, count the separate areas of those labels
        for current_lbl in np.unique(current_img_bbox):
            if current_lbl == 0:
                continue
            # now count the separate instances of roots
            current_img_bbox_rootmask = current_img_bbox == current_lbl
                # plt.imshow(current_img_bbox_rootmask)
            rprops = regionprops(label(current_img_bbox_rootmask))
            # now count the roots in this image, only if size >= min_count
            lbl_areas = [rprop.area for rprop in rprops if rprop.area >= min_count]
            # and save
            img_mask_bbox_lblcount[CURRENT_LABEL-1, current_lbl-1] = len(lbl_areas)

        list_img_isolatedplants[CURRENT_LABEL-1] = current_img_bbox
        
    # plt.imshow(img_mask)
        
    return list_img_isolatedplants, img_mask_bbox_lblcount, img_mask_rprops
    
def plot_separate_plants(list_img_isolatedplants, lbl_count, nr_to_plot = 10):
    """
    Multi panel plant plot.
    
    Create a figure with multiple panels, each corresponding to an individual
    plant, based on list_img_isolatedplants.
    """
    # nr_to_plot = 10; lbl_count = img_mask_bbox_lblcount
    
    list_img_isolatedplants_toplot = \
        list_img_isolatedplants[:np.min([len(list_img_isolatedplants), nr_to_plot])]
        
    n_plants = len(list_img_isolatedplants_toplot)
    n_rows = n_plants // 10
    n_cols = int(np.ceil(n_plants/n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*4))
    axes_flt = np.atleast_1d(axes).flatten()
    
    for i, img in enumerate(list_img_isolatedplants_toplot):
        if img is not None:
            axes_flt[i].imshow(img, cmap=pl_utils.cmap_plantclasses)
            axes_flt[i].set_title(f"Count: {lbl_count[i]}")
        else:
            axes_flt[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
def plot_mask_and_bboxes(labeled_mask, the_rprops, curr_file=None):
    """
    Show plant labels plus bboxes from rprops.
    
    Simply plot a labeled mask in the plant color scheme, 
    and throw some bboxes on top using rprops.
    """
    
    # initialize figure
    plt.figure(figsize=(10/2.54, 10/2.54))
    
    # plot the plate
    plt.imshow(labeled_mask, cmap=pl_utils.cmap_plantclasses)
    
    for idx, rprop in enumerate(the_rprops):
        minr, minc, maxr, maxc = rprop.bbox
        # outline bbox
        rect = plt.Rectangle((minc, minr), maxc - minc, maxr - minr,
                             edgecolor='red', facecolor='none')
        plt.gca().add_patch(rect)
        # add plant label
        plt.text(maxc, minr, str(idx), color='red', fontsize=6)
    
    if not curr_file is None:
        # save
        save_path = \
            os.path.join(curr_file.outputdir, 'lenplots/', curr_file.subdir, 
                         curr_file.filebasename + "_indiv-plants.pdf")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    
    return None
    
    
# %%
