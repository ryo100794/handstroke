"""Review-only hysteresis on observed grayscale ink, not a replacement recognizer.

Dark ink intensity convention. All added pixels have measured optical evidence.
The returned candidates are not declared stroke assignments and are not passed
to recognition or dictionary-guided reconstruction.
"""
import numpy as np
from scipy import ndimage as ndi
STRUCTURE=np.ones((3,3),bool)

def hysteresis(gray,strong_threshold,weak_threshold,contrast=None,minimum_contrast=0):
    g=np.asarray(gray)
    if g.ndim!=2 or not 0<=strong_threshold<=weak_threshold<=255:
        raise ValueError("invalid grayscale image or thresholds")
    strong=g<=strong_threshold
    weak=g<=weak_threshold
    if contrast is not None:
        if np.shape(contrast)!=g.shape:raise ValueError("contrast shape differs")
        weak &= np.asarray(contrast)>=minimum_contrast
    weak |= strong
    linked=ndi.binary_propagation(strong,structure=STRUCTURE,mask=weak)
    return strong,linked&~strong,weak&~linked

def weak_ink_review(gray,clean_mask,strong_threshold,weak_delta=35,background_window=15,minimum_contrast=25):
    """Local light-background estimate + observed weak threshold.

    Start from the *unchanged* production cleaned-mask seeds. A candidate pixel
    must satisfy an absolute relaxed threshold and minimum local contrast;
    local background is a maximum filter followed by a median filter.
    The connected, isolated and removed-strong-evidence classes are disjoint.
    All are optional review evidence, never hard ink or inferred pen order.
    """
    g=np.asarray(gray,dtype=np.uint8);clean=np.asarray(clean_mask,dtype=bool)
    if g.ndim!=2 or clean.shape!=g.shape or background_window<3 or background_window%2!=1 or weak_delta<0:
        raise ValueError("invalid review geometry")
    bg=ndi.median_filter(ndi.maximum_filter(g,size=background_window,mode='nearest'),size=3)
    contrast=bg.astype(np.int16)-g.astype(np.int16)
    strong=g<=strong_threshold
    if np.any(clean&~strong):raise ValueError("clean mask not subset of source threshold")
    eligible=(g<=min(255,strong_threshold+weak_delta))&(contrast>=minimum_contrast)
    eligible|=strong
    linked=ndi.binary_propagation(clean,structure=STRUCTURE,mask=eligible)
    added=linked&~clean&~strong
    isolated=eligible&~linked&~strong
    removed_strong=strong&~clean
    assert not np.any(added&isolated) and not np.any(added&removed_strong) and not np.any(isolated&removed_strong)
    return dict(original_clean=clean.copy(),connected_weak=added,isolated_weak=isolated,
                removed_strong=removed_strong,background=bg,contrast=contrast,
                strong_threshold=int(strong_threshold),weak_threshold=int(min(255,strong_threshold+weak_delta)))

def source_review(image,clean_mask,threshold,polarity):
    """Source pixel coordinate evidence, with deterministic bounded page work."""
    from .glyph_budget import mask_evidence
    g=np.asarray(image.convert('L'))
    if g.shape!=np.shape(clean_mask):raise ValueError("source shape mismatch")
    if g.size>4_000_000:
        return dict(status='review_budget',stage='weak_ink_review',source_shape_px=list(g.shape),limit_pixels=4_000_000)
    flip=polarity=='light-ink' or (polarity=='auto' and np.median(np.r_[g[0],g[-1],g[:,0],g[:,-1]])<128)
    if flip:g=255-g
    r=weak_ink_review(g,clean_mask,threshold)
    return dict(status='review_only',coordinates='original source image pixel coordinates',
                used_for_recognition=False,used_for_ordered_reconstruction=False,
                strong_threshold=r['strong_threshold'],weak_threshold=r['weak_threshold'],
                local_background_window=15,minimum_contrast=25,
                original_clean=mask_evidence(r['original_clean']),
                connected_weak=mask_evidence(r['connected_weak']),
                isolated_weak=mask_evidence(r['isolated_weak']),
                removed_strong=mask_evidence(r['removed_strong']))
