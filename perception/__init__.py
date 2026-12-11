"""Egocentric depth/RGB perception, tabletop clustering, and active 2-DoF gaze control."""

from perception.camera import DepthFrame, EgocentricDepthCamera
from perception.scene_tracker import (
    ActiveGazeController,
    DetectedObject,
    TabletopPerceptionPipeline,
)

__all__ = [
    "ActiveGazeController",
    "DepthFrame",
    "DetectedObject",
    "EgocentricDepthCamera",
    "TabletopPerceptionPipeline",
]
