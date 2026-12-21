"""Shared left / center / right sector rules for Basira-Net.

Every module that turns an angle into a direction (the spatial engine, the
spoken alerts and the dashboard) uses the same edge, so an object is never
shown as CENTER while being announced "on the right".
"""

from __future__ import annotations

# Objects within +/- this many degrees of straight ahead are "center".
# dashboard.html mirrors this value in its SECTOR_EDGE_DEG constant.
SECTOR_EDGE_DEG: float = 12.0


def classify_sector(angle_deg: float) -> str:
    """Classify a horizontal polar angle into "left", "center" or "right"."""
    if angle_deg < -SECTOR_EDGE_DEG:
        return "left"
    if angle_deg > SECTOR_EDGE_DEG:
        return "right"
    return "center"
