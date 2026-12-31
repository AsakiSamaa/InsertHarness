"""Use FINEST's free insert and fixed socket in the JAKA workcell.

Only the asset pair is imported. The Panda arena's grasp constraints and
gravity compensation do not belong to a pickup from the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np

from simulation.finest.envs.assets import load_insert_asset
from simulation.finest.envs.tasks.insertion.contract import INSERTION_CONTRACT_V2


KINDS = ("circle", "usb_a")


@lru_cache
def _source(kind):
    if kind not in KINDS:
        raise ValueError(f"unsupported FINEST part for JAKA: {kind}")
    return load_insert_asset(f"{kind}_clearance_0p5mm_rect_fixture_rlscale1p5_v3")


@dataclass(frozen=True)
class Part:
    kind: str
    length_mm: float
    width_mm: float
    grip_width_mm: float
    grasp_mm: float
    depth_mm: float
    clearance_mm: float
    symmetry_order: int
    phase_tolerance_deg: float | None

    def geometry(self, data):
        """Scores for evaluation only. Insertion and release still require contact evidence."""
        peg, socket = data.body("peg"), data.body("fixture")
        frame = socket.xmat.reshape(3, 3).T
        relative = frame @ peg.xmat.reshape(3, 3)
        offset = frame @ (data.site("tip").xpos - data.site("entry").xpos) * 1000
        axis = relative[:, 2]  # From the tip towards the grasp point.
        tip_error = np.linalg.norm(offset[:2])
        entry_error = None
        if axis[2] > 1e-6:
            entry_error = float(np.linalg.norm(offset[:2] - offset[2] * axis[:2] / axis[2]))
        yaw = 0.
        if self.symmetry_order:
            period = 360. / self.symmetry_order
            angle = np.degrees(np.arctan2(relative[1, 0], relative[0, 0]))
            yaw = (angle + period / 2) % period - period / 2

        # StandardInsertionEnv scores the two body roots. The insert's root is
        # below the tip by the thickness of the socket base, even when tilted.
        root = frame @ (peg.xpos - socket.xpos)
        contract = INSERTION_CONTRACT_V2
        native = (np.linalg.norm(root[:2]) < contract.success_xy_threshold
                  and root[2] * 1000 < self.depth_mm * contract.success_height_fraction
                  and (not self.symmetry_order or abs(yaw) <= self.phase_tolerance_deg))
        depth = self.depth_mm - root[2] * 1000
        tip_depth = -offset[2]
        seated = native and entry_error is not None and self.depth_mm - .1 <= tip_depth <= self.depth_mm + .01
        if seated and self.kind == "circle":
            # The native benchmark's XY tolerance exceeds the actual clearance.
            # Retain JAKA's conservative cylinder envelope for the seat verdict.
            radius = self.width_mm / 2
            extra = radius * (1. / axis[2] - 1.)
            deepest = tip_depth + radius * np.linalg.norm(axis[:2])
            seated = (max(entry_error, tip_error) + extra <= self.clearance_mm + 1e-9
                      and deepest <= self.depth_mm + .01)
        return dict(depth_mm=float(depth), tip_depth_mm=float(tip_depth),
                    tip_error_mm=float(tip_error), entry_error_mm=entry_error,
                    tilt_deg=float(np.degrees(np.arccos(np.clip(axis[2], -1., 1.)))),
                    yaw_deg=float(yaw), native=bool(native), seated=bool(seated))


@lru_cache
def part(kind) -> Part:
    """Read exported dimensions in mm. The JAKA jaws close along world X at zero yaw."""
    source = _source(kind)
    meta = source.metadata
    width = 1000 * meta["peg_exported_outer_profile_size_m"]
    scale = meta["sim_scale"]
    return Part(kind=kind, length_mm=scale * meta["total_length_mm"], width_mm=width,
                grip_width_mm=width * meta["handle_collision_profile_scale"],
                grasp_mm=scale * meta["grasp_site_from_tip_mm"],
                depth_mm=1000 * meta["rl_insertion_depth_m"],
                clearance_mm=500 * meta["clearance_exported_m"],  # per side
                symmetry_order=source.yaw_symmetry_order, phase_tolerance_deg=source.phase_tolerance_deg)


def install(root, assets, kind, *, jaka_colors=True):
    """Replace the loose JAKA peg and fixture in memory, before building its legacy ring."""
    source = _source(kind)
    world = root.find("worldbody")
    current = world.find("body[@name='peg']")
    fixture = world.find("body[@name='fixture']")
    if current is None or current.find("freejoint") is None or fixture is None:
        raise ValueError("FINEST parts require the free-peg pickup workcell")

    xml = ET.parse(source.xml_path)
    for mesh in xml.findall("asset/mesh"):
        path = source.xml_path.parent / mesh.get("file")
        assets[path.name] = path.read_bytes()
        mesh.set("file", path.name)
    root.find("asset").extend(xml.find("asset"))
    names = source.names
    peg = xml.find(f"worldbody/body[@name='{names['peg_body']}']")
    socket = xml.find(f"worldbody/body[@name='{names['socket_body']}']")

    # Preserve both XY locations, with the tip resting on the table, not the body root.
    tip = peg.find(f"site[@name='{names['tip_site']}']")
    x, y, _ = current.get("pos").split()
    table_z = float(fixture.get("pos").split()[2])
    root_z = table_z - float(tip.get("pos").split()[2])
    peg.attrib.update(name="peg", pos=f"{x} {y} {root_z:.12g}")
    socket.attrib.update(name="fixture", pos=fixture.get("pos"), mocap="true")
    peg.find("freejoint").set("name", "free_peg")
    peg.find(f"geom[@name='{names['peg_collision_geom']}']").set("name", "peg")
    socket.find(f"geom[@name='{names['socket_bottom_contact_geom']}']").set("name", "bottom")
    tip.attrib.update(name="tip", quat="0 1 0 0")  # JAKA tip site +Z points into the bore.
    peg.find(f"site[@name='{names['grasp_site']}']").set("name", "grasp")
    socket.find(f"site[@name='{names['socket_entry_site']}']").set("name", "entry")
    socket.find(f"site[@name='{names['socket_bottom_site']}']").set("name", "socket_bottom")

    materials = {"peg_mat": "brass", "peg_handle_mat": "brass", "peg_shell_mat": "brass",
                 "socket_wall_mat": "steel", "socket_floor_mat": "graphite"}
    for body in (peg, socket):
        for geom in body.findall("geom"):
            if geom.get("group") == "3":
                # JAKA's default condim=4 would add torsional friction to the
                # original FINEST interface. Render only the source visual meshes.
                geom.attrib.setdefault("condim", "3")
                geom.set("rgba", "0 0 0 0")
            elif jaka_colors:
                key = geom.get("material", "").removeprefix(source.asset_id + "_")
                if key in materials:
                    geom.set("material", materials[key])
    world.remove(current)
    world.remove(fixture)
    world.extend((socket, peg))
