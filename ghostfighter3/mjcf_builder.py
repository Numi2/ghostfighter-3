from __future__ import annotations
from pathlib import Path
import copy
import json
import math
import xml.etree.ElementTree as ET
from .unitree_model import load_g1_spec
from .config import SOURCE_G1_XML, ArenaConfig

TEAM_MASKS = {
    "red": {"contype": "2", "conaffinity": "5", "rgba": "0.85 0.12 0.08 1"},
    "blue": {"contype": "4", "conaffinity": "3", "rgba": "0.08 0.25 0.90 1"},
}

BODY_SHAPES: list[tuple[str, dict[str, str]]] = [
    ("pelvis", {"type": "box", "size": "0.115 0.075 0.075", "pos": "0 0 -0.015", "rgba": "0.22 0.22 0.24 1"}),
    ("waist_yaw", {"type": "box", "size": "0.105 0.070 0.065", "rgba": "0.55 0.55 0.58 1"}),
    ("waist_roll", {"type": "box", "size": "0.105 0.070 0.065", "rgba": "0.55 0.55 0.58 1"}),
    ("torso", {"type": "box", "size": "0.145 0.090 0.175", "pos": "0 0 0.075", "rgba": "0.86 0.86 0.82 1"}),
    ("head", {"type": "sphere", "size": "0.082", "pos": "0 0 0.02", "rgba": "0.75 0.75 0.78 1"}),
    ("hip_pitch", {"type": "sphere", "size": "0.050", "rgba": "0.35 0.35 0.38 1"}),
    ("hip_roll", {"type": "sphere", "size": "0.050", "rgba": "0.35 0.35 0.38 1"}),
    ("hip_yaw", {"type": "capsule", "size": "0.038 0.090", "rgba": "0.42 0.42 0.44 1"}),
    ("knee", {"type": "capsule", "size": "0.036 0.110", "rgba": "0.40 0.40 0.42 1"}),
    ("ankle_pitch", {"type": "sphere", "size": "0.038", "rgba": "0.20 0.20 0.22 1"}),
    ("ankle_roll", {"type": "box", "size": "0.112 0.043 0.018", "pos": "0.035 0 -0.018", "rgba": "0.05 0.05 0.06 1"}),
    ("shoulder", {"type": "sphere", "size": "0.043"}),
    ("elbow", {"type": "capsule", "size": "0.032 0.092"}),
    ("wrist", {"type": "capsule", "size": "0.029 0.067"}),
]


def _find_robot_body(root: ET.Element) -> ET.Element:
    for wb in root.findall("worldbody"):
        for body in wb.findall("body"):
            if body.attrib.get("name") == "pelvis":
                return body
    raise ValueError("Missing Unitree G1 pelvis body in source MJCF.")


def _shape_for_body(body_name: str, team: str) -> dict[str, str]:
    base = {"type": "sphere", "size": "0.035", "rgba": TEAM_MASKS[team]["rgba"]}
    for key, shape in BODY_SHAPES:
        if key in body_name:
            base = dict(shape)
            if "rgba" not in base:
                base["rgba"] = TEAM_MASKS[team]["rgba"]
            break
    base.setdefault("pos", "0 0 0")
    return base


def _clean_and_add_primitives(root_body: ET.Element, team: str) -> None:
    masks = TEAM_MASKS[team]
    for body in root_body.iter("body"):
        body_name = body.attrib.get("name", "body")
        for geom in list(body.findall("geom")):
            body.remove(geom)
        shape = _shape_for_body(body_name, team)
        geom_attrib = {
            "name": f"{body_name}_collision",
            "type": shape["type"],
            "size": shape["size"],
            "pos": shape.get("pos", "0 0 0"),
            "rgba": shape.get("rgba", masks["rgba"]),
            "contype": masks["contype"],
            "conaffinity": masks["conaffinity"],
            "friction": "1.1 0.004 0.0001",
            "condim": "3",
        }
        body.append(ET.Element("geom", geom_attrib))
        if body_name.endswith("wrist_yaw_link"):
            side = "left" if body_name.startswith("left") else "right"
            body.append(ET.Element("site", {"name": f"{side}_fist", "pos": "0.088 0 0", "size": "0.026", "rgba": masks["rgba"]}))
            body.append(ET.Element("geom", {
                "name": f"{body_name}_fist_collision", "type": "sphere", "pos": "0.088 0 0", "size": "0.044",
                "rgba": masks["rgba"], "contype": masks["contype"], "conaffinity": masks["conaffinity"],
                "friction": "1.0 0.004 0.0001", "condim": "3"}))
        if body_name == "torso_link":
            body.append(ET.Element("site", {"name": "torso_center", "pos": "0 0 0.10", "size": "0.024", "rgba": "1 0.85 0 1"}))
            body.append(ET.Element("site", {"name": "head_target", "pos": "0 0 0.32", "size": "0.020", "rgba": "1 1 1 1"}))
        if body_name.endswith("ankle_roll_link"):
            side = "left" if body_name.startswith("left") else "right"
            body.append(ET.Element("site", {"name": f"{side}_foot", "pos": "0.035 0 -0.020", "size": "0.020", "rgba": "0 1 0 1"}))


def _prefix(elem: ET.Element, prefix: str) -> None:
    # Prefix internal MJCF names and references. Mesh refs are already removed.
    for node in elem.iter():
        for attr in ("name", "joint", "site"):
            if attr in node.attrib and node.attrib[attr]:
                node.attrib[attr] = prefix + node.attrib[attr]


def _append_robot(world: ET.Element, source_body: ET.Element, team: str, pos: tuple[float, float, float], quat: str) -> None:
    body = copy.deepcopy(source_body)
    body.attrib["pos"] = f"{pos[0]} {pos[1]} {pos[2]}"
    body.attrib["quat"] = quat
    _clean_and_add_primitives(body, team)
    _prefix(body, f"{team}_")
    world.append(body)


def build_g1_duel_mjcf(source_xml: str | Path = SOURCE_G1_XML, out_path: str | Path | None = None, arena: ArenaConfig | None = None) -> Path:
    arena = arena or ArenaConfig()
    source_xml = Path(source_xml)
    if out_path is None:
        out_path = source_xml.parent / "generated_g1_duel_primitive.xml"
    out_path = Path(out_path)
    src_root = ET.parse(source_xml).getroot()
    source_body = _find_robot_body(src_root)
    spec = load_g1_spec(source_xml)
    joint_force_ranges = {j.name: j.torque_range for j in spec.joints}

    mj = ET.Element("mujoco", {"model": "ghostfighter3_unitree_g1_29dof_duel"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(mj, "option", {"timestep": str(arena.timestep), "integrator": "RK4", "solver": "Newton", "iterations": "40", "gravity": "0 0 -9.81"})
    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", {"damping": "0.22", "armature": "0.018", "limited": "true"})
    ET.SubElement(default, "geom", {"solref": "0.012 1", "solimp": "0.92 0.97 0.001", "margin": "0.0015"})
    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", {"type": "skybox", "builtin": "gradient", "rgb1": "0.04 0.06 0.08", "rgb2": "0 0 0", "width": "512", "height": "512"})
    ET.SubElement(asset, "texture", {"type": "2d", "name": "arena_grid", "builtin": "checker", "rgb1": "0.18 0.18 0.20", "rgb2": "0.07 0.07 0.08", "mark": "edge", "markrgb": "0.7 0.7 0.7", "width": "300", "height": "300"})
    ET.SubElement(asset, "material", {"name": "arena_mat", "texture": "arena_grid", "texrepeat": "7 7", "reflectance": "0.18"})
    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(world, "light", {"name": "key", "pos": "0 -2.5 4.0", "dir": "0 1 -2", "directional": "true", "diffuse": "0.85 0.85 0.85"})
    ET.SubElement(world, "light", {"name": "rim", "pos": "0 2.5 3.0", "dir": "0 -1 -1", "directional": "true", "diffuse": "0.25 0.25 0.30"})
    ET.SubElement(world, "geom", {"name": "floor", "type": "plane", "size": "5 5 0.05", "material": "arena_mat", "friction": "1.2 0.004 0.0001", "contype": "1", "conaffinity": "6"})
    he = arena.half_extent
    wall_specs = [
        ("north_wall", (0, he, 0.10), (he, 0.035, 0.10)),
        ("south_wall", (0, -he, 0.10), (he, 0.035, 0.10)),
        ("east_wall", (he, 0, 0.10), (0.035, he, 0.10)),
        ("west_wall", (-he, 0, 0.10), (0.035, he, 0.10)),
    ]
    for name, pos, size in wall_specs:
        ET.SubElement(world, "geom", {"name": name, "type": "box", "pos": f"{pos[0]} {pos[1]} {pos[2]}", "size": f"{size[0]} {size[1]} {size[2]}", "rgba": "0.2 0.2 0.25 0.45", "contype": "1", "conaffinity": "6"})
    _append_robot(world, source_body, "red", arena.red_spawn, "1 0 0 0")
    _append_robot(world, source_body, "blue", arena.blue_spawn, "0 0 0 1")

    actuator = ET.SubElement(mj, "actuator")
    for team in ("red", "blue"):
        for joint in spec.joints:
            lo, hi = joint_force_ranges[joint.name]
            ET.SubElement(actuator, "motor", {"name": f"{team}_{joint.name}", "joint": f"{team}_{joint.name}", "ctrllimited": "true", "ctrlrange": f"{lo} {hi}", "gear": "1"})
    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "headlight", {"diffuse": "0.6 0.6 0.6", "ambient": "0.18 0.18 0.18", "specular": "0.45 0.45 0.45"})
    ET.SubElement(visual, "global", {"azimuth": "-135", "elevation": "-22"})
    ET.SubElement(mj, "statistic", {"center": "0 0 0.8", "extent": "2.2"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(mj, space="  ")
    ET.ElementTree(mj).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def write_model_manifest(source_xml: str | Path, out_path: str | Path) -> Path:
    spec = load_g1_spec(source_xml)
    data = {
        "source_xml": str(Path(source_xml).name),
        "model_name": spec.model_name,
        "dof": spec.dof,
        "total_inertial_mass_kg_from_mjcf": spec.total_mass,
        "joint_names": spec.joint_names,
        "mesh_files_referenced_by_official_mjcf": list(spec.mesh_files),
        "note": "GhostFighter 3 preserves the official Unitree G1 kinematic tree, inertials, joint limits, and actuator force ranges. The generated duel model replaces mesh geoms with procedural collision primitives so the repository runs without bundling large STL files; scripts/fetch_unitree_g1_assets.py fetches the visual meshes for full-resolution visualization when network access is available.",
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    return out_path
