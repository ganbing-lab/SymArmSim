"""Build an isolated MuJoCo scene from the local Arm-Sim assets."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .calibration import JOINTS, limits_from_snapshot
from .cameras import DEFAULT_CAMERA_MASS_G, FULL_HD, attach
from .fingers import finger_contacts

MODEL_ROOT = Path(__file__).resolve().parents[1]
TABLE = .565
HALF = np.array([.011, .015, .020])
BIN_RADIUS = .056  # half the inside width of the square tray
BOTTOM = .003
RIM = .034
HZ = 50
SUBSTEPS = 10
TASK = "把桌上的积木夹起放进蓝色盒子"


@dataclass(frozen=True)
class Layout:
    seed: int
    pick: tuple
    goal: tuple
    rgb: tuple
    light: float

    @classmethod
    def sample(cls, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        rng = np.random.default_rng(seed)
        colors = ((.97, .19, .08), (.52, .20, .85), (.13, .72, .38), (.96, .52, .04))
        return cls(seed, (rng.uniform(.428, .478), rng.uniform(.108, .146), TABLE + HALF[2]),
                   (rng.uniform(.421, .453), rng.uniform(-.036, -.006), TABLE + BOTTOM + HALF[2]),
                   colors[rng.integers(len(colors))], rng.uniform(.35, .60))


def _vec(values):
    return " ".join(map(str, values))


def _box(parent, name, pos, size, color, **kwargs):
    ET.SubElement(parent, "geom", name=name, type="box", pos=_vec(pos), size=_vec(size),
                  rgba=_vec((*color, 1)), **kwargs)


def _camera(parent, name, eye, target, up, fovy, **attributes):
    direction = np.subtract(target, eye)
    right = np.cross(direction, up)
    vertical = np.cross(right, direction)
    ET.SubElement(parent, "camera", name=name, pos=_vec(eye),
                  xyaxes=_vec([*right, *vertical]), fovy=str(fovy), **attributes)


def _appearance(root, path):
    """Use the matching URDF visuals without changing inertia or convex contact shapes."""
    urdf = ET.parse(path).getroot()
    colors = {mat.get("name"): mat.find("color").get("rgba") for mat in urdf.findall("material")}
    for link in urdf.findall("link"):
        body = root.find(f".//body[@name='{link.get('name')}']")
        for geom in body.findall("geom"):
            geom.set("rgba", "0 0 0 0")
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if visual.find("origin") is not None or mesh.get("scale"):
                raise ValueError("expected Arm-Sim visuals in link coordinates")
            filename = mesh.get("filename")
            name = Path(filename).stem
            ET.SubElement(root.find("asset"), "mesh", name=name, file=filename)
            ET.SubElement(body, "geom", type="mesh", mesh=name, rgba=colors[visual.find("material").get("name")],
                          contype="0", conaffinity="0", mass="0", group="1")


# World +X forward, +Y to the wearer's left, +Z up. The flat underside of
# Link0_frame.stl is y = -53.11258 mm, not the horizontal face below J1.
MOUNT_Y = -.05311258
WAIST_Y = MOUNT_Y - .008 - .16
WAIST_Z = .80
GRAPHITE = (.16, .21, .26)


def _waist(root):
    """A fixed dress form and belt, including a vertical left mounting plate."""
    world = root.find("worldbody")
    if not np.allclose(np.fromstring(world.find("body[@name='Link0']").get("pos"), sep=" "),
                       [0, 0, WAIST_Z]):
        raise ValueError("unexpected Arm-Sim base position, check waist registration")
    # The support post holds the torso, clear of the rotating first link.
    body = ET.SubElement(world, "body", name="waist", pos=_vec([0, WAIST_Y, WAIST_Z]))
    _box(body, "mount", (0, .164, 0), (.040, .004, .034), (.95, .49, .13))
    _box(body, "belt", (0, -.045, 0), (.095, .115, .045), GRAPHITE)
    _box(body, "support", (0, .115, 0), (.039, .045, .025), GRAPHITE)
    _box(body, "buckle", (.101, 0, 0), (.006, .039, .03), (.41, .53, .59))
    # Elliptical cross sections of a generic torso fixture (z, depth/2, width/2).
    rings = [(-.18, .083, .132), (-.135, .115, .166), (-.074, .113, .16),
             (-.04, .09, .144), (.04, .09, .144), (.10, .102, .155),
             (.205, .119, .187), (.253, .103, .203), (.274, .083, .198),
             (.299, .071, .12), (.31, .062, .068), (.355, .06, .065)]
    # Separate convex collision hulls preserve the clearance at the belt.
    _form(root, body, "hips", rings[:4])
    # Leave space for the top rail and the camera at the left side of the belt.
    _form(root, body, "torso", rings[4:])
    ET.SubElement(body, "geom", name="stand", type="cylinder", size=".031 .318",
                  pos="0 0 -.482", rgba=".16 .21 .26 1")
    ET.SubElement(body, "geom", name="foot", type="cylinder", size=".17 .012",
                  pos="0 0 -.788", rgba=".16 .21 .26 1")


def _form(root, body, name, rings):
    angle = np.arange(32) * np.pi / 16
    vertices = []
    for z, x, y in rings:
        left = min(y, .060 + .50 * z) if z > 0 else y
        vertices.extend((x * np.cos(a), (left if a < np.pi else y) * np.sin(a), z) for a in angle)
    faces = []
    for level in range(len(rings) - 1):
        for i in range(32):
            a, b = 32 * level + i, 32 * level + (i + 1) % 32
            faces.extend([(a, b, b + 32), (a, b + 32, a + 32)])
    for i in range(1, 31):
        top = len(vertices) - 32
        faces.extend([(0, i + 1, i), (top, top + i, top + i + 1)])
    ET.SubElement(root.find("asset"), "mesh", name=name, vertex=_vec(np.ravel(vertices)),
                  face=_vec(np.ravel(faces)), smoothnormal="true")
    ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, rgba=".44 .56 .62 1")


def _workspace(root, layout, basis, camera_mass_g):
    world = root.find("worldbody")
    world.find("light").attrib.update(diffuse=_vec([layout.light] * 3), type="directional")
    root.find("visual/headlight").attrib.update(diffuse=".47 .47 .47", ambient=".39 .40 .42")
    root.find("statistic").attrib.update(center=".292 -.095 .728", extent="1.28")
    root.find("visual/global").attrib.update(azimuth="-128", elevation="-24",
                                             offwidth=str(FULL_HD[0]), offheight=str(FULL_HD[1]))
    _waist(root)
    _box(world, "table", (.505, WAIST_Y, TABLE - .014), (.275, .48, .014), (.72, .66, .55))
    _box(world, "edge", (.505, WAIST_Y, TABLE - .032), (.274, .479, .004), GRAPHITE)
    for i, x in enumerate((.258, .752)):
        for j, y in enumerate((WAIST_Y - .45, WAIST_Y + .45)):
            _box(world, f"leg{i}{j}", (x, y, (TABLE - .036) / 2), (.018, .018, (TABLE - .036) / 2), GRAPHITE)
    x, y, _ = layout.goal
    _box(world, "base", (x, y, TABLE + BOTTOM / 2), (BIN_RADIUS, BIN_RADIUS, BOTTOM / 2),
         (.28, .54, .83))
    for axis in (0, 1):
        for side in (-1, 1):
            pos = [x, y, TABLE + RIM / 2]
            pos[axis] += side * (BIN_RADIUS + .004)
            size = [BIN_RADIUS, BIN_RADIUS, RIM / 2]
            size[axis] = .004
            if axis == 0:
                size[1] += .008
            _box(world, f"rim{axis}_{side}", pos, size, (.08, .32, .74))
    block = ET.SubElement(world, "body", name="block", pos=_vec(layout.pick))
    ET.SubElement(block, "freejoint", name="object")
    _box(block, "brick", (0, 0, 0), HALF, layout.rgb, group="2", mass=".025", priority="1",
         friction="1.5 .005 .0002", solref=".005 1", condim="4")
    attach(root, basis, WAIST_Y, WAIST_Z, camera_mass_g)
    # Inspection only. Follow translation with a world-fixed orientation so
    # both treads stay in view when the block tips or falls.
    _camera(block, "grasp", (0, -.145, .090), (0, 0, .004), (0, 0, 1), 30, mode="track")
    _camera(world, "overview", (1.24, 1.14, 1.36), (.292, -.095, .728), (0, 0, 1), 36)
    _camera(world, "mounting", (.36, .154, .947), (0, -.049, .80), (0, 0, 1), 35)


def build(layout, directory=None, *, detailed=True, camera_mass_g=DEFAULT_CAMERA_MASS_G):
    if type(camera_mass_g) not in (float, int) or not np.isfinite(camera_mass_g) or camera_mass_g <= 0:
        raise ValueError("camera_mass_g must be a positive finite number in grams")
    config = json.loads(Path(__file__).with_name("executor.json").read_text(encoding="utf-8-sig"))
    folder = (Path(directory) if directory is not None else MODEL_ROOT) / "model"
    path = folder / "arm.xml"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}，请用 --arm-sim 指定 Arm-Sim 根目录")
    root = ET.parse(path).getroot()
    root.remove(root.find("keyframe"))
    root.find("option").set("impratio", "15")
    # Consecutive arm links are explicitly excluded by Arm-Sim. Allow the
    # welded wrist camera to contact Link5 and the adjacent moving finger.
    ET.SubElement(root.find("option"), "flag", filterparent="disable")
    limits = limits_from_snapshot(config)
    for name, bounds in zip(JOINTS, limits, strict=True):
        root.find(f".//joint[@name='{name}']").set("range", _vec(bounds))
        root.find(f"actuator/position[@name='{name}']").set("ctrlrange", _vec(bounds))

    # Tool x points down the fingers, z along the opening, in the fixed jaw's frame.
    def axis(name):
        return -np.fromstring(root.find(f".//joint[@name='{name}']").get("axis"), sep=" ")

    x, y = axis("J6"), axis("grip")
    basis = np.column_stack((x, y, np.cross(x, y)))
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7):
        raise ValueError("unexpected Arm-Sim tool axes")
    if detailed:
        _appearance(root, folder / "arm.urdf")
    finger_contacts(root, folder, basis, detailed=detailed)
    _workspace(root, layout, basis, camera_mass_g)
    # Reading mesh bytes also works with non-ASCII Windows paths. Hash the actual model inputs.
    assets = {mesh.get("file"): (folder / mesh.get("file")).read_bytes()
              for mesh in root.findall("asset/mesh[@file]")}
    xml = ET.tostring(root, encoding="unicode")
    digest = sha256(xml.encode())
    for content in assets.values():
        digest.update(content)
    model = mj.MjModel.from_xml_string(xml, assets=assets)
    if (model.nq != 14 or model.nv != 13 or model.nu != 7 or model.opt.timestep * SUBSTEPS != 1 / HZ
            or any(model.joint(k).qposadr[0] != i or model.actuator(i).name != k
                   or model.actuator(i).trnid[0] != model.joint(k).id for i, k in enumerate(JOINTS))):
        raise ValueError("expected Arm-Sim 7-axis model and 2 ms timestep")
    return model, basis, config, digest.hexdigest()
