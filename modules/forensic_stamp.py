"""Compositing helpers for selected-frame authenticity stamps."""

from __future__ import annotations

import cv2
import numpy as np


STAMP_COLORS_BGR = {
    "FAKE": (31, 56, 214),
    "REAL": (91, 111, 31),
    "INCONCLUSIVE": (43, 137, 184),
    "UNAVAILABLE": (112, 112, 112),
}


def _overlap_area(rect_a, rect_b) -> int:
    left = max(rect_a[0], rect_b[0])
    top = max(rect_a[1], rect_b[1])
    right = min(rect_a[2], rect_b[2])
    bottom = min(rect_a[3], rect_b[3])
    return max(0, right - left) * max(0, bottom - top)


def overlay_authenticity_stamp(
    image_bytes: bytes | None,
    label: str,
    face_box: tuple[int, int, int, int] | list[int] | None = None,
) -> bytes | None:
    """Return a stamped PNG, placing the stamp in the least face-obstructing corner."""
    if image_bytes is None:
        return None
    decoded = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if decoded is None:
        raise ValueError("Could not decode the selected frame for its authenticity stamp.")

    label = label if label in STAMP_COLORS_BGR else "UNAVAILABLE"
    height, width = decoded.shape[:2]
    color = STAMP_COLORS_BGR[label]
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.55, min(1.6, min(width, height) / 500.0))
    thickness = max(1, int(round(scale * 2.2)))
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, scale, thickness
    )
    max_text_width = int(width * 0.38)
    if text_width > max_text_width:
        scale *= max_text_width / text_width
        thickness = max(1, int(round(scale * 2.2)))
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, scale, thickness
        )

    padding_x = max(12, int(width * 0.014))
    padding_y = max(10, int(height * 0.02))
    stamp_width = text_width + padding_x * 2
    stamp_height = text_height + baseline + padding_y * 2
    rotation_buffer = max(8, int(max(stamp_width, stamp_height) * 0.08))
    patch_width = stamp_width + rotation_buffer * 2
    patch_height = stamp_height + rotation_buffer * 2

    patch = np.zeros((patch_height, patch_width, 4), dtype=np.uint8)
    x1 = rotation_buffer
    y1 = rotation_buffer
    x2 = x1 + stamp_width - 1
    y2 = y1 + stamp_height - 1
    cv2.rectangle(patch, (x1, y1), (x2, y2), (18, 18, 18, 82), -1)
    cv2.rectangle(patch, (x1, y1), (x2, y2), (*color, 240), 3, cv2.LINE_AA)
    cv2.putText(
        patch,
        label,
        (x1 + padding_x, y1 + padding_y + text_height),
        font,
        scale,
        (245, 245, 245, 255),
        thickness,
        cv2.LINE_AA,
    )

    rotation = cv2.getRotationMatrix2D(
        (patch_width / 2.0, patch_height / 2.0), -7.0, 1.0
    )
    rotated = cv2.warpAffine(
        patch,
        rotation,
        (patch_width, patch_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    margin = min(
        max(4, int(min(width, height) * 0.025)),
        max(0, (min(width, height) - 1) // 2),
    )
    max_patch_width = max(1, width - 2 * margin)
    max_patch_height = max(1, height - 2 * margin)
    if patch_width > max_patch_width or patch_height > max_patch_height:
        resize_scale = min(
            max_patch_width / patch_width,
            max_patch_height / patch_height,
        )
        patch_width = max(1, int(patch_width * resize_scale))
        patch_height = max(1, int(patch_height * resize_scale))
        rotated = cv2.resize(
            rotated,
            (patch_width, patch_height),
            interpolation=cv2.INTER_AREA,
        )
    candidates = [
        (margin, margin),
        (max(margin, width - patch_width - margin), margin),
        (margin, max(margin, height - patch_height - margin)),
        (
            max(margin, width - patch_width - margin),
            max(margin, height - patch_height - margin),
        ),
    ]
    face_rect = None
    if face_box is not None and len(face_box) == 4:
        face_rect = tuple(int(value) for value in face_box)

    def placement_cost(position):
        x, y = position
        rect = (x, y, x + patch_width, y + patch_height)
        if face_rect is None:
            return 0
        return _overlap_area(rect, face_rect)

    place_x, place_y = min(candidates, key=placement_cost)
    place_x = min(max(0, place_x), max(0, width - patch_width))
    place_y = min(max(0, place_y), max(0, height - patch_height))
    roi = decoded[
        place_y:place_y + patch_height,
        place_x:place_x + patch_width,
    ]
    overlay = rotated[:, :, :3].astype(np.float32)
    alpha = rotated[:, :, 3:4].astype(np.float32) / 255.0
    blended = roi.astype(np.float32) * (1.0 - alpha) + overlay * alpha
    decoded[
        place_y:place_y + patch_height,
        place_x:place_x + patch_width,
    ] = np.clip(blended, 0, 255).astype(np.uint8)

    success, encoded = cv2.imencode(".png", decoded)
    if not success:
        raise RuntimeError("Could not encode the stamped frame image.")
    return encoded.tobytes()
