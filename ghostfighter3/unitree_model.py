from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import re

@dataclass(frozen=True)
class JointSpec:
    name: str
    axis: tuple[float, float, float]
    qrange: tuple[float, float]
    torque_range: tuple[float, float]
    parent_body: str

@dataclass(frozen=True)
class UnitreeG1Spec:
    source_xml: Path
    model_name: str
    joints: tuple[JointSpec, ...]
    mesh_files: tuple[str, ...]
    body_names: tuple[str, ...]
    total_mass: float

    @property
    def dof(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]


def _parse_vec(text: str, n: int, default: float = 0.0) -> tuple[float, ...]:
    vals = [float(x) for x in text.split()] if text else []
    vals += [default] * (n - len(vals))
    return tuple(vals[:n])


def _find_robot_body(root: ET.Element) -> ET.Element:
    for wb in root.findall("worldbody"):
        for body in wb.findall("body"):
            if body.attrib.get("name") == "pelvis":
                return body
    raise ValueError("Could not find Unitree G1 root body named 'pelvis'.")


def load_g1_spec(source_xml: str | Path) -> UnitreeG1Spec:
    source_xml = Path(source_xml)
    root = ET.parse(source_xml).getroot()
    robot = _find_robot_body(root)
    actuator = root.find("actuator")
    if actuator is None:
        raise ValueError("Source MJCF has no <actuator> section.")
    # Map joint -> parent body.
    parent: dict[int, str] = {}
    for body in robot.iter("body"):
        for joint in body.findall("joint"):
            parent[id(joint)] = body.attrib.get("name", "")
    joint_by_name: dict[str, tuple[ET.Element, str]] = {}
    for body in robot.iter("body"):
        for joint in body.findall("joint"):
            name = joint.attrib.get("name")
            if name and joint.attrib.get("type") != "free":
                joint_by_name[name] = (joint, body.attrib.get("name", ""))
    joints: list[JointSpec] = []
    for motor in actuator.findall("motor"):
        jn = motor.attrib["joint"]
        joint, body_name = joint_by_name[jn]
        qrange = _parse_vec(joint.attrib.get("range", "-3.14 3.14"), 2)
        trange = _parse_vec(joint.attrib.get("actuatorfrcrange", motor.attrib.get("ctrlrange", "-50 50")), 2)
        axis = _parse_vec(joint.attrib.get("axis", "0 0 1"), 3)
        joints.append(JointSpec(jn, axis, (qrange[0], qrange[1]), (trange[0], trange[1]), body_name))
    meshes = sorted(set(re.findall(r'file="([^"]+\.STL)"', source_xml.read_text())))
    masses = [float(inert.attrib.get("mass", "0")) for inert in robot.iter("inertial")]
    bodies = [b.attrib.get("name", "") for b in robot.iter("body")]
    return UnitreeG1Spec(source_xml, root.attrib.get("model", "unitree_g1"), tuple(joints), tuple(meshes), tuple(bodies), float(sum(masses)))
