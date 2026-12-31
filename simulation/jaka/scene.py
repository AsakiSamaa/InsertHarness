"""Build the JAKA workcell in memory. All MJCF lengths are in metres."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets/peginhole"
CAMERAS = ("external", "wrist")
SIDES = 128
PEG_RADIUS = 0.006
HOLE_DEPTH = 0.022
FLOOR_Z = 0.003  # relative to the fixture base
ENTRY_Z = FLOOR_Z + HOLE_DEPTH
PLATE_RADIUS = 0.056
MESH_PATH = Path("src/jaka_description/meshes/jaka_zu5_meshes")
LINKS = ("link0", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6")


def _numbers(values):
    return " ".join(f"{x:.12g}" for x in np.ravel(values))


def _arm_visuals(root, assets):
    """Only replace the visual layer if the user has local JAKA meshes."""
    configured = os.getenv("JAKA_ROS2_ROOT")
    candidates = (
        [Path(configured).expanduser()]
        if configured
        else [ASSETS.parent / "ros2_ws"]
    )
    for directory in candidates:
        if directory.name != "jaka_zu5_meshes":
            directory = directory / MESH_PATH
        if all((directory / f"{link}.STL").is_file() for link in LINKS):
            break
    else:
        if configured:
            raise FileNotFoundError(f"JAKA_ROS2_ROOT has no ZU5 mesh set: {configured}")
        return  # Portable primitive arm is already present in the MJCF.
    for link in LINKS:
        body = root.find(f".//body[@name='{link}']")
        old = next(g for g in body.findall("geom") if g.get("class") in ("visual", "joint_cover"))
        body.remove(old)
        filename = f"{link}.STL"
        assets[filename] = (directory / filename).read_bytes()
        ET.SubElement(root.find("asset"), "mesh", name=link, file=filename)
        color = ".29 .33 .38 1" if link in ("link0", "Link6") else ".82 .84 .86 1"
        ET.SubElement(
            body, "geom", {"class": "visual"}, type="mesh", mesh=link, rgba=color, mass="0"
        )


def _ring_visual(asset, fixture, name, material, inner, outer):
    """Revolve a closed radial/height profile for appearance only."""
    profile = [(inner, FLOOR_Z), (outer, FLOOR_Z), (outer, ENTRY_Z), (inner, ENTRY_Z)]
    angles = (np.arange(SIDES) + 0.5) * 2 * np.pi / SIDES
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1) / np.cos(np.pi / SIDES)
    vertices = []
    faces = []
    for k, (radius, z) in enumerate(profile):
        vertices.extend((radius * x, radius * y, z) for x, y in directions)
        a, b = k * SIDES, (k + 1) % len(profile) * SIDES
        for i in range(SIDES):
            j = (i + 1) % SIDES
            faces.extend([(a + i, a + j, b + j), (a + i, b + j, b + i)])
    ET.SubElement(asset, "mesh", name=name, vertex=_numbers(vertices), face=_numbers(faces))
    ET.SubElement(
        fixture, "geom", {"class": "trim"}, name=name, type="mesh", mesh=name, material=material
    )


def _fixture(root, clearance_mm):
    """A ring of convex sectors. The apothem sets the minimum radial clearance."""
    asset = root.find("asset")
    fixture = root.find(".//body[@name='fixture']")
    fixture.find("site[@name='entry']").set("pos", _numbers([0, 0, ENTRY_Z]))
    radius = PEG_RADIUS + clearance_mm / 1000
    angle = np.pi / SIDES
    half_width = np.tan(angle)
    # One reusable convex wedge, bounded by planes tangent to the nominal bore.
    xy = [
        (radius, -radius * half_width),
        (PLATE_RADIUS, -PLATE_RADIUS * half_width),
        (PLATE_RADIUS, PLATE_RADIUS * half_width),
        (radius, radius * half_width),
    ]
    vertices = [(x, y, z) for z in (FLOOR_Z, ENTRY_Z) for x, y in xy]
    ET.SubElement(asset, "mesh", name="sector", vertex=_numbers(vertices))
    for i in range(SIDES):
        ET.SubElement(
            fixture,
            "geom",
            {"class": "part"},
            name=f"wall_{i}",
            type="mesh",
            mesh="sector",
            euler=_numbers([0, 0, i * 2 * angle]),
            group="3",
            rgba="0 0 0 0",
            mass="0",
        )
    # A flush steel bushing in a blue plate. The interior is open all the way to the floor.
    lip = radius + 0.0002
    _ring_visual(asset, fixture, "bore", "graphite", radius, lip)
    _ring_visual(asset, fixture, "bushing", "steel", lip, 0.014)
    _ring_visual(asset, fixture, "seat", "black", 0.014, 0.01445)
    _ring_visual(asset, fixture, "housing", "anodized", 0.01445, PLATE_RADIUS)
    for x in (-0.031, 0.031):
        for y in (-0.031, 0.031):
            for r, z, mat in (
                (0.0043, -0.00045, "black"),
                (0.0036, -0.00035, "steel"),
                (0.0017, -0.00028, "graphite"),
            ):
                ET.SubElement(
                    fixture,
                    "geom",
                    {"class": "trim"},
                    pos=_numbers([x, y, ENTRY_Z + z]),
                    size=_numbers([r, 0.0005]),
                    material=mat,
                )


def _loose_peg(root, hand, world):
    """Parallel jaw approximation for the small stroke used in this task."""
    base = hand.find("body[@name='robotiq_base']")
    peg = base.find("body[@name='peg']")
    base.remove(peg)
    world.append(peg)
    peg.set("pos", "-.229 .46 .745")
    peg.set("quat", "0 1 0 0")
    ET.SubElement(peg, "freejoint", name="free_peg")
    # Keep a fixed tool frame for IK, even when the fingers are empty.
    ET.SubElement(base, "site", name="tcp", pos="0 0 .196", size=".001", rgba="0 0 0 0")
    for side, sign in (("right", 1), ("left", -1)):
        prefix = f"robotiq_{side}_"
        jaw = ET.SubElement(base, "body", name=prefix + "carriage")
        ET.SubElement(
            jaw,
            "joint",
            name=side,
            type="slide",
            axis=f"0 {sign} 0",
            range="-.003 .008",
            damping="32",
            armature=".005",
        )
        for part in ("driver", "spring_link"):
            link = base.find(f"body[@name='{prefix}{part}']")
            base.remove(link)
            jaw.append(link)
        # One continuous rubber contact patch per side. Torsional and rolling
        # friction represent the finite area of a compressed pad.
        pad = jaw.find(f".//body[@name='{prefix}pad']")
        pad.remove(pad.find(f"geom[@name='{prefix}pad2']"))
        pad.find(f"geom[@name='{prefix}pad1']").attrib.update(
            pos="0 -.0026 .01875",
            size=".011 .004 .01875",
            condim="6",
            priority="3",
            friction="1.2 .008 .005",
            solref=".001 1",
            solimp=".97 .999 .00005",
        )
        for geom in jaw.findall(".//geom[@class='r2f85_collision']"):
            # Rigid linkage meshes overlap the gripper base by construction.
            geom.set("contype", "2")
            geom.set("conaffinity", "0")
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=side + "_servo",
            joint=side,
            kp="10000",
            ctrlrange="-.003 .008",
            forcerange="-24 24",
        )


def build_model(
    clearance_mm: float = 0.1, *, use_meshes: bool = True, pick=False, cameras=None, finest_kind=None
) -> mujoco.MjModel:
    """Compose local assets without writing to the source projects or loading ROS."""
    if not 0.01 <= clearance_mm <= 3:
        raise ValueError("radial clearance must be between 0.01 and 3 mm")
    arm = ASSETS / "jaka_zu5"
    root = ET.parse(arm / "jaka_zu5.xml").getroot()
    hand = ET.parse(arm / "robotiq_2f85_body.xml").getroot()[0]
    flange = root.find(".//body[@name='Link6']")
    flange.remove(flange.find("include"))
    flange.append(hand)
    scene = ET.parse(ASSETS / "workcell.xml").getroot()
    root.set("model", scene.get("model"))
    for node in scene:
        if node.tag in ("asset", "worldbody", "default"):
            root.find(node.tag).extend(node)
        else:
            root.append(node)
    world = root.find("worldbody")
    if pick:
        _loose_peg(root, hand, world)
    position = np.array([-0.735, 0.83, 1.32])
    back = position - [-0.055, 0.35, 0.98]
    right = np.cross([0, 0, 1], back)
    ET.SubElement(
        world,
        "camera",
        name="external",
        mode="fixed",
        pos=_numbers(position),
        xyaxes=_numbers([right, np.cross(back, right)]),
        fovy="50",
    )
    assets = {p.name: p.read_bytes() for p in (ASSETS / "robotiq_2f85/assets").glob("*.stl")}
    if use_meshes:
        _arm_visuals(root, assets)
    if finest_kind is None:
        _fixture(root, clearance_mm)
    else:
        if not pick:
            raise ValueError("JAKA with a FINEST workpiece requires a free peg")
        from .finest_parts import install

        install(root, assets, finest_kind)
    if cameras is not None:
        cameras.install(root)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
