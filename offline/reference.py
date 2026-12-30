
"""Build a diagnostic held-peg reference from one continuous, passive recording."""
import numpy as np


def _frame(folder, view):
    if view["parent"] != "base" or view["pose_time_s"] is None:
        raise ValueError("no measured frame transform")
    with np.load(folder / view["path"]) as frame:
        if frame["parent"].item() != "base":
            raise ValueError("wrist data not registered")
        return dict(
            K=frame["K"],
            T_world_camera=frame["T_parent_camera"],
            rgb=frame["rgb"],
            measured_depth_m=frame["depth_m"],
            depth_m=frame["depth_m"],
        )
