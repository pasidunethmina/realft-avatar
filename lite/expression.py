"""Shared FLAME expression and facial landmark formats for the v2 student."""
import numpy as np

EXPRESSION_SIZE = 109
# FLAME's static 68-point layout. Group order is eyes, lips, eyebrows.
FACE_LANDMARKS = (36, 37, 39, 41, 42, 43, 45, 47, *range(60, 68), 19, 21, 22, 24)


def expression_code(params):
    code = np.concatenate([params[k] for k in ("expression", "jaw_pose", "eye_pose")], axis=-1)
    if code.ndim != 2 or code.shape[1] != EXPRESSION_SIZE or not np.isfinite(code).all():
        raise ValueError("expected finite FLAME expression (100), jaw (3), and eye (6) values")
    return code.astype(np.float32)


def facial_landmarks(flame, vertices, rotation, translation, focal):
    """Evaluate the same barycentric facial landmarks in training and inference."""
    from gagavatar.libs.flame_model.FLAME import reselect_eyes

    triangles = flame.faces_tensor[flame.full_lmk_faces_idx.reshape(-1)].long()
    weights = flame.full_lmk_bary_coords.reshape(-1, 3).float()
    points = (vertices[:, triangles] * weights[None, :, :, None]).sum(dim=2)
    points = reselect_eyes(vertices, points)[:, list(FACE_LANDMARKS)]
    view = points @ rotation + translation[:, None, :]
    return -focal * view[..., :2] / view[..., 2:3].clamp_min(1e-6)


def architecture_options(args):
    """Architecture flags shared by training, evaluation and rendering."""
    return {name: args.get(name, False) for name in
            ("expression_film", "anatomical_heatmaps", "local_refine", "reference_detail",
             "facial_patches", "native_reference_detail", "mouth_patch",
             "highres_landmarks", "expression_reference_gate", "separate_face_features", "mouth_features",
             "direct_expression", "eyes_only", "geometry_flow", "personal_basis")}
