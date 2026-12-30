"""Declared polygon sections on rendered stereo edges. Synthetic images only."""
import cv2
import numpy as np
import pytest

from src.planning.workpiece import Workpiece
from src.vision.section_fit import measure_section


def camera(position, look, f=1100.0):
    position, look = np.array(position, float), np.array(look, float)
    z = (look - position) / np.linalg.norm(look - position)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.column_stack((x, np.cross(z, x), z)), position
    return dict(K=np.array([[f, 0, 639.5], [0, f, 479.5], [0, 0, 1]]), T_world_camera=pose)


def draw(cam, outline, rng):
    points = np.column_stack((outline, np.full(len(outline), 100.0))) / 1000
    pose, scale = cam["T_world_camera"], 4
    uv = (points - pose[:3, 3]) @ pose[:3, :3] @ cam["K"].T
    uv = uv[:, :2] / uv[:, 2:]
    image = np.full((960 * scale, 1280 * scale, 3), 165, np.uint8)
    cv2.fillPoly(image, [np.rint((uv + 0.5) * scale).astype(np.int32)], (45, 45, 50))
    image = cv2.resize(image, (1280, 960), interpolation=cv2.INTER_AREA)
    return dict(cam, rgb=np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8))


@pytest.mark.parametrize("section", [dict(shape="polygon", sides=4, across_flats_mm=10),
                                     dict(shape="polygon", sides=6, across_flats_mm=10)], ids=["square", "hexagon"])
def test_center_and_yaw_of_a_regular_hole(section):
    part, rng = Workpiece.parse(dict(name="t", section=section)), np.random.default_rng(1)
    for yaw in (5.0, 48.0, 131.0):
        a = np.deg2rad(yaw)
        outline = 1.02 * part.outline_mm @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [1.0, 401.0]
        frames = dict(external=draw(camera([0.25, 0.15, 0.45], [0, 0.4, 0.1]), outline, rng),
                      wrist=draw(camera([-0.1, 0.35, 0.4], [0, 0.4, 0.1]), outline, rng))
        fit = measure_section(frames, dict(center_mm=[1.5, 400.4, 100.0]), part)
        assert not fit["issues"], fit
        assert fit["center_mm"][:2] == pytest.approx([1.0, 401.0], abs=0.25)
        assert abs(part.yaw_error_deg(fit["yaw_deg"], yaw)) < 1.0


def test_wrong_section_is_flagged():
    part = Workpiece.parse(dict(name="t", section=dict(shape="rectangle", size_mm=[12, 4.5])))
    square = 5 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1.0]]) + [0, 400]
    frame = draw(camera([0.25, 0.15, 0.45], [0, 0.4, 0.1]), square, np.random.default_rng(2))
    assert measure_section(dict(external=frame), dict(center_mm=[0, 400, 100.0]), part)["issues"]
