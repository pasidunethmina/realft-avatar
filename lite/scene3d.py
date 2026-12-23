"""Receiver-side placement of a v2 portrait on a cached camera background."""
import cv2
import numpy as np

# Eye corners and outer points of the inner lip contour in the two layouts.
CAMERA_POINTS = [33, 133, 362, 263, 78, 308]
FLAME_POINTS = [0, 2, 4, 6, 8, 12]
PLACEMENT_SHAPE = (len(CAMERA_POINTS), 2)
# Render-to-plate fade below the mouth, in eye-to-mouth distances: fully the
# render at the first value (about the chin), fully the plate's torso at the second.
BODY_FADE = (0.9, 1.6)


def camera_placement(result):
    if result.code.no_face or result.landmarks is None:
        return np.full(PLACEMENT_SHAPE, np.nan, dtype=np.float32)
    return np.asarray(result.landmarks[CAMERA_POINTS, :2], dtype=np.float32)


def fit_portrait(canvas_shape, portrait_shape, placement, flame):
    if not np.isfinite(placement).all() or not np.isfinite(flame).all():
        return None
    height, width = canvas_shape[:2]
    source = (flame[FLAME_POINTS] + 1) * .5 * (np.array(portrait_shape[1::-1]) - 1)
    target = placement * (width, height)
    eye_span = np.linalg.norm(target[3] - target[0])
    if eye_span < 20:
        return None
    affine, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
    if affine is None:
        return None
    error = np.linalg.norm(cv2.transform(source[None], affine)[0] - target, axis=1)
    if np.median(error) > .12 * eye_span or np.max(error) > .38 * eye_span:
        return None

    return affine, source


def compose_scene(background, portrait, placement, flame, body=False):
    """Return a composite, or None if the face placement is unreliable.

    body=True: the background already holds the caller's real torso (see
    prepare_scene3d.py --keep-body), so the render is faded out below the chin
    instead of being extended down to the frame edge."""
    fit = fit_portrait(background.shape, portrait.shape, placement, flame)
    if fit is None:
        return None
    affine, source = fit
    height, width = background.shape[:2]
 
    # The model renders against black. Closing and filling the main contour
    # retains dark features inside the foreground.
    small = cv2.resize(portrait, (128, 128), interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(small)
    peak = cv2.max(cv2.max(blue, green), red)
    mask = cv2.threshold(peak, 10, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    mask.fill(0)
    cv2.drawContours(mask, [contour], 0, 255, cv2.FILLED)
    if body:
        # Edge pixels are mixed with the black render background; drop that
        # fringe rather than paste a dark outline onto a real room.
        mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((5, 5), np.uint8)), (7, 7), 0)
    else:
        mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (5, 5), 0)
    alpha = cv2.resize(mask, portrait.shape[1::-1]).astype(np.float32) / 255

    if body:
        eye_y = source[:4, 1].mean()
        mouth_y = source[4:, 1].mean()
        span = mouth_y - eye_y
        rows = np.arange(portrait.shape[0], dtype=np.float32)
        fade = np.clip((mouth_y + BODY_FADE[1] * span - rows) / ((BODY_FADE[1] - BODY_FADE[0]) * span), 0, 1)
        alpha *= fade[:, None]
        # Never let the square crop's own edges show against the plate.
        h, w = alpha.shape
        border = max(h, w) // 12
        ramp_y = np.clip(np.minimum(rows, h - 1 - rows) / border, 0, 1)
        cols = np.arange(w, dtype=np.float32)
        ramp_x = np.clip(np.minimum(cols, w - 1 - cols) / border, 0, 1)
        alpha *= ramp_y[:, None] * ramp_x[None, :]
    else:
        # Continue the bottom strip to the camera boundary when the square crop
        # ends partway down the torso. This is a texture extension, not body motion.
        camera_bottom = np.float32([[[0, height], [width, height]]])
        bottom = cv2.transform(camera_bottom, cv2.invertAffineTransform(affine))[0, :, 1].max()
        pad = int(np.clip(np.ceil(bottom) - portrait.shape[0], 0, portrait.shape[0]))
        if pad:
            portrait = cv2.copyMakeBorder(portrait, 0, pad, 0, 0, cv2.BORDER_REPLICATE)
            alpha = cv2.copyMakeBorder(alpha, 0, pad, 0, 0, cv2.BORDER_REPLICATE)

    h, w = portrait.shape[:2]
    corners = cv2.transform(np.float32([[[0, 0], [w, 0], [0, h], [w, h]]]), affine)[0]
    x, y, w, h = cv2.boundingRect(corners)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
    if x0 >= x1 or y0 >= y1:
        return None
    affine[:, 2] -= [x0, y0]
    size = (x1-x0, y1-y0)
    weights = cv2.warpAffine(alpha, affine, size)
    patch = cv2.warpAffine(portrait, affine, size)
    output = background.copy()
    roi = output[y0:y1, x0:x1]
    roi[:] = cv2.blendLinear(patch, roi, weights, 1-weights)
    return output
