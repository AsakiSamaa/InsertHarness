"""Offline startup check for the eight FINEST tasks, without hardware or a model."""

import argparse

import numpy as np

from .scene import CAMERAS, Scene, cases


def _check_rgbd(scene: Scene, frames: dict) -> None:
    assert set(frames) == set(CAMERAS)
    for camera in CAMERAS:
        frame = frames[camera]
        assert frame["time_s"] == scene.data.time
        assert frame["rgb"].shape == (scene.height, scene.width, 3)
        assert frame["depth_mm"].shape == (scene.height, scene.width)
        assert frame["depth_mm"].max() > 0
        assert frame["K"].shape == (3, 3)
        assert frame["T_world_camera"].shape == (4, 4)
        for key in ("rgb", "depth_mm", "K", "T_world_camera"):
            assert np.isfinite(frame[key]).all(), (camera, key)


def _check_vision(scene: Scene, frames: dict) -> None:
    from tools.vision.shape_fit import measure_scene

    report = measure_scene(scene, frames)
    assert not report["issues"], (scene.kind, report["issues"])
    section = {
        "usb_a": 2, "type_c": 2, "charger": 2, "circle": 0,
        "triangle": 3, "square": 4, "pentagon": 5, "octagon": 8,
    }
    assert report["socket"]["section"] == section[scene.kind]
    assert report["socket"]["openings"] == (2 if scene.kind == "charger" else 1)
    np.testing.assert_allclose(
        np.subtract(report["socket"]["center_mm"], report["tip"]["tip_mm"]),
        report["relative"]["shift_mm"],
    )
    np.testing.assert_allclose(np.linalg.norm(report["held"]["axis"]), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgbd", action="store_true", help="Render and validate both RGB-D views")
    parser.add_argument("--vision", action="store_true", help="Also validate the shape fitter on the first frame")
    args = parser.parse_args()
    for kind, params in cases():
        with Scene(**params) as scene:
            if args.rgbd or args.vision:
                frames = scene.sense()
                _check_rgbd(scene, frames)
                if args.vision:
                    _check_vision(scene, frames)
            start = scene.data.time
            wrench = scene.step_pose(scene.pos, scene.rot)
            assert not scene.invalid, (kind, scene.invalid)
            assert wrench.shape == (6,) and np.isfinite(wrench).all(), kind
            assert np.isfinite(scene.data.qpos).all(), kind
            np.testing.assert_allclose(scene.data.time - start, scene.env.control_dt)
            assert not scene.score()["invalid"], kind
            print(f"{kind} OK", flush=True)


if __name__ == "__main__":
    main()
