"""Receiver-side placement of a v2 portrait on a cached camera background."""
import cv2
import numpy as np

# Eye corners and outer points of the inner lip contour in the two layouts.
CAMERA_POINTS = [33, 133, 362, 263, 78, 308]
FLAME_POINTS = [0, 2, 4, 6, 8, 12]
PLACEMENT_SHAPE = (len(CAMERA_POINTS), 2)


def camera_placement(result):
    if result.code.no_face or result.landmarks is None:
        return np.full(PLACEMENT_SHAPE, np.nan, dtype=np.float32)
    return np.asarray(result.landmarks[CAMERA_POINTS, :2], dtype=np.float32)


def compose_scene(background, portrait, placement, flame):
    """Return a composite, or None if the face placement is unreliable."""
    if not np.isfinite(placement).all() or not np.isfinite(flame).all():
        return None
    height, width = background.shape[:2]
    source = (flame[FLAME_POINTS] + 1) * .5 * (np.array(portrait.shape[1::-1]) - 1)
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
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (5, 5), 0)
    alpha = cv2.resize(mask, portrait.shape[1::-1]).astype(np.float32) / 255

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
