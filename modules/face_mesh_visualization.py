"""Color-coded visualization for MediaPipe Face Mesh landmarks."""

import cv2
import numpy as np


ROI_LANDMARK_INDICES = {
    "Forehead": (
        10, 338, 297, 332, 284, 251, 389, 356, 276, 283, 282, 295, 285,
        8, 55, 65, 52, 53, 46, 54, 103, 67, 109,
    ),
    # MediaPipe's left-eye landmarks are on image-right in an unmirrored frame.
    "Left cheek": (
        345, 346, 347, 348, 349, 350, 352, 376, 433, 416, 434, 432,
        427, 425, 423, 400, 365, 379,
    ),
    "Right cheek": (
        116, 117, 118, 119, 120, 121, 123, 126, 142, 203, 205, 207,
        210, 202, 172, 58, 132, 93, 234,
    ),
}

ROI_COLORS_RGB = {
    "Forehead": "#00CFE8",
    "Left cheek": "#20C997",
    "Right cheek": "#A78BFA",
}

ROI_COLORS_BGR = {
    "Forehead": (232, 207, 0),
    "Left cheek": (151, 201, 32),
    "Right cheek": (250, 139, 167),
}

MESH_COLOR_BGR = (219, 213, 209)
WARNING_AMBER_BGR = (66, 185, 245)
WARNING_RED_BGR = (68, 68, 239)


def draw_face_mesh_overlay(
    frame: np.ndarray,
    landmark_points: np.ndarray,
    connections,
) -> tuple[np.ndarray, dict[str, str]]:
    """Draw the mesh and anatomical ROI overlays without changing frame data."""
    height, width = frame.shape[:2]
    canvas = frame.copy()
    overlay = canvas.copy()
    roi_status: dict[str, str] = {}
    roi_polygons = {}

    for name, indices in ROI_LANDMARK_INDICES.items():
        if max(indices) >= len(landmark_points):
            roi_status[name] = "invalid"
            continue

        raw_points = landmark_points[np.asarray(indices)]
        finite = np.isfinite(raw_points).all(axis=1)
        if finite.sum() < 3:
            roi_status[name] = "invalid"
            continue

        in_bounds = (
            finite
            & (raw_points[:, 0] >= 0)
            & (raw_points[:, 0] < width)
            & (raw_points[:, 1] >= 0)
            & (raw_points[:, 1] < height)
        )
        roi_points = np.rint(np.clip(
            raw_points[finite], (0, 0), (width - 1, height - 1)
        )).astype(np.int32)
        if len(roi_points) < 3:
            roi_status[name] = "invalid"
            continue
        polygon = cv2.convexHull(roi_points.reshape(-1, 1, 2))

        area = abs(cv2.contourArea(polygon))
        outside_ratio = 1.0 - float(in_bounds.sum()) / len(indices)
        if outside_ratio > 0.25 or area < height * width * 0.0002:
            roi_status[name] = "invalid"
            continue
        elif outside_ratio > 0:
            roi_status[name] = "unstable"
        else:
            roi_status[name] = "stable"

        roi_polygons[name] = (indices, polygon, area)

    # In side-profile views, suppress a cheek that is severely foreshortened/hidden
    if "left_cheek" in roi_polygons and "right_cheek" in roi_polygons:
        l_area = roi_polygons["left_cheek"][2]
        r_area = roi_polygons["right_cheek"][2]
        if l_area < r_area * 0.30:
            roi_status["left_cheek"] = "invalid"
            del roi_polygons["left_cheek"]
        elif r_area < l_area * 0.30:
            roi_status["right_cheek"] = "invalid"
            del roi_polygons["right_cheek"]

    for name, (indices, polygon, _area) in roi_polygons.items():
        cv2.fillPoly(overlay, [polygon], ROI_COLORS_BGR[name])
    roi_polygons = {name: (indices, polygon) for name, (indices, polygon, _area) in roi_polygons.items()}

    cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)

    for start, end in connections:
        if min(start, end) < 0 or max(start, end) >= len(landmark_points):
            continue
        endpoints = landmark_points[[start, end]]
        if not np.isfinite(endpoints).all():
            continue
        p1, p2 = (tuple(np.rint(point).astype(int)) for point in endpoints)
        visible, p1, p2 = cv2.clipLine((0, 0, width, height), p1, p2)
        if visible:
            cv2.line(canvas, p1, p2, MESH_COLOR_BGR, 1, cv2.LINE_AA)

    for name, (indices, polygon) in roi_polygons.items():
        status = roi_status[name]
        boundary_color = {
            "stable": ROI_COLORS_BGR[name],
            "unstable": WARNING_AMBER_BGR,
            "invalid": WARNING_RED_BGR,
        }[status]
        cv2.polylines(canvas, [polygon], True, boundary_color, 1, cv2.LINE_AA)

        for x, y in polygon.reshape(-1, 2):
            cv2.circle(canvas, (int(x), int(y)), 2, ROI_COLORS_BGR[name], -1, cv2.LINE_AA)

    return canvas, roi_status
