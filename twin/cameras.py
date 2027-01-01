"""One adjustable USB camera assembly, two mounts and two pinhole lenses."""
from dataclasses import dataclass
from math import atan, cos, degrees, sin
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class Lens:
    width: int
    height: int
    focal_px: float

    @property
    def fovy(self):
        return degrees(2 * atan(self.height / (2 * self.focal_px)))

    def fit(self, width, height):
        """Largest centred image with the sensor aspect in a viewport."""
        scale = min(width / self.width, height / self.height)
        return max(1, round(self.width * scale)), max(1, round(self.height * scale))


# Scale both fits by image height. For the old 4:3 wrist capture this assumes
# a centred horizontal crop from the 16:9 sensor, with no vertical crop.
FULL_HD = (1920, 1080)
LENSES = {"chest": Lens(*FULL_HD, 455 * FULL_HD[1] / 720),
          "wrist": Lens(*FULL_HD, 449 * FULL_HD[1] / 480)}
DEFAULT_CAMERA_MASS_G = 40.
VIEWS = tuple(LENSES)
BLACK = (.125, .14, .155)
METAL = (.39, .44, .48)
CASE_HALF = (18., 5.5, 18.)
CASE_RADIUS = 1.6
ARC_RADIUS = 10.33
ARC_WIDTH = 3.5
PIVOT = 26.  # mm from mounting plane
PUPIL = 14.  # mm along optical axis from pivot


def renderer_for(model):
    lens = LENSES["chest"]
    return mj.Renderer(model, width=lens.width, height=lens.height)


def render_rgb(renderer, data, name):
    """Render at the native sensor resolution. Display scaling happens afterwards."""
    lens = LENSES[name]
    if (renderer.width, renderer.height) != (lens.width, lens.height):
        raise ValueError(f"{name} requires a {lens.width}x{lens.height} renderer")
    renderer.update_scene(data, camera=name)
    return renderer.render()


def _dynamics(data, name, parent, local):
    """Aggregate both welded bodies at their common COM, in the parent axes."""
    mount = data.body(name + "_mount")
    com = mount.subtree_com
    inertia = np.zeros((3, 3))
    for body in (mount, data.body(name + "_head")):
        props = data.model.body(body.id)
        axes = local @ body.ximat.reshape(3, 3)
        delta = local @ (body.xipos - com)
        inertia += axes @ np.diag(props.inertia) @ axes.T
        inertia += props.mass[0] * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
    return dict(mass_kg=float(data.model.body(mount.id).subtreemass[0]),
                com_parent_m=(local @ (com - parent.xpos)).tolist(),
                inertia_com_parent_kg_m2=inertia.tolist())


def calibration(data):
    """Estimated ideal pinholes in the image orientation of the recorded MP4s."""
    result = {}
    for name, lens in LENSES.items():
        parent = "Link0" if name == "chest" else "gripper_fixed"
        body, camera = data.body(parent), data.cam(name)
        local = body.xmat.reshape(3, 3).T
        pose = np.eye(4)
        # OpenCV convention: right, down, forward. Translation in metres.
        pose[:3, :3] = local @ camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        pose[:3, 3] = local @ (camera.xpos - body.xpos)
        result[name] = dict(model="estimated_pinhole", width=lens.width, height=lens.height,
                            K=[[lens.focal_px, 0, lens.width / 2], [0, lens.focal_px, lens.height / 2],
                               [0, 0, 1]], parent=parent, T_parent_camera=pose.tolist(),
                            dynamics=_dynamics(data, name, body, local))
    return result


def _vec(values):
    return " ".join(f"{v:.10g}" for v in values)


def _mm(values):
    return _vec(np.asarray(values) * .001)


def _case(asset):
    """Rounded square shell with a slight bevel on both faces."""
    x, y, z = CASE_HALF
    vertices = []
    for side in (-1, 1):
        for depth, radius in ((y, CASE_RADIUS - .5), (y - .5, CASE_RADIUS)):
            for sx in (-1, 1):
                for sz in (-1, 1):
                    for angle in np.linspace(0., np.pi / 2, 6):
                        vertices.extend((sx * (x - CASE_RADIUS + radius * cos(angle)), side * depth,
                                         sz * (z - CASE_RADIUS + radius * sin(angle))))
    ET.SubElement(asset, "mesh", name="camera_case", vertex=_mm(vertices))


def _plate(asset):
    """Extrude a perforated foot. The five openings are holes in the visual mesh."""
    # Four contours from centre bore to outer edge. Widen the two straight
    # slots to 3 mm and wrap the 3.5 mm curved slots around the centre.
    vertices, faces, edges = [], [], set()
    for i in range(72):
        angle = np.deg2rad(5 * i)
        c, s = np.cos(angle), np.sin(angle)
        outer = max(13., min(19 / max(abs(c), .01), 4 / max(abs(s), .01)))
        radii = (2.6, ARC_RADIUS - ARC_WIDTH / 2, ARC_RADIUS + ARC_WIDTH / 2, outer)
        points = [(r * c, r * s) for r in radii]
        # Align the two slot corners and the outer corners of the 38 x 8 strip.
        if i % 36 in (0, 1, 35):
            y = 0. if i % 36 == 0 else 1.5 * np.sign(s)
            points[1:] = [(x * np.sign(c), y) for x in (7, 14, 19)]
        elif i % 36 in (2, 34):
            points[1:] = [(x * np.sign(c), y * np.sign(s))
                          for x, y in ((8., 1.9), (12., 2.8), (19., 4.))]
        vertices.extend(points)
        for j in range(3):
            if j == 1 and (i % 36 in (0, 35) or 11 <= i % 36 < 25):
                continue
            a, b = i * 4 + j, (i + 1) % 72 * 4 + j
            faces.extend([(a, a + 1, b), (b, a + 1, b + 1)])
            for edge in ((a, a + 1), (a + 1, b + 1), (b + 1, b), (b, a)):
                if edge[::-1] in edges:
                    edges.remove(edge[::-1])
                else:
                    edges.add(edge)
    n = len(vertices)
    xyz = [(x, y, z) for z in (1.2, 0.) for x, y in vertices]
    faces += [(a + n, c + n, b + n) for a, b, c in faces]
    for a, b in sorted(edges):
        faces.extend([(b, a, a + n), (b, a + n, b + n)])
    ET.SubElement(asset, "mesh", name="camera_foot", vertex=_mm(np.ravel(xyz)),
                  face=_vec(np.ravel(faces)), inertia="convex")


def _part(parent, name, pos, size=None, color=BLACK, axis=None, *, mass=None, **attrs):
    # Arm-Sim computes inertial tensors from group 2 only. Nonstructural
    # surface details are included in the shell mass and have no contacts.
    if size is not None:
        attrs.update(size=_mm(size), type="box" if axis is None else "cylinder")
    if axis is not None:
        attrs["zaxis"] = _vec(axis)
    contact = "0" if mass is None else "1"
    ET.SubElement(parent, "geom", name=name, pos=_mm(pos), rgba=_vec((*color, 1)),
                  contype=contact, conaffinity=contact, group="2" if mass else "1",
                  mass=str(mass or 0.), **attrs)


def _housing(mount, head, name, holes, mass_g):
    """Dimensions in mm. Local X points right, Y out of the lens, Z up."""
    # Nominal grams: 10 bracket + fasteners, 22 housing + PCB, 8 optics.
    # Scale the complete rigid assembly, preserving its estimated centre of mass.
    g = .001 * mass_g / 40.
    _part(mount, name + "_foot", (0, 0, 0), type="mesh", mesh="camera_foot", mass=4.5 * g)
    for i, (x, y) in enumerate(holes):
        _part(mount, f"{name}_bolt{i}", (x, y, -.9), (1.5, 2.1), METAL, (0, 0, 1), mass=.25 * g)
        _part(mount, f"{name}_cap{i}", (x, y, 2.2), (2.8, 1.), METAL, (0, 0, 1), mass=.4 * g)
        _part(mount, f"{name}_socket{i}", (x, y, 3.21), (1.15, .02), BLACK, (0, 0, 1))
    for side in (-1, 1):
        _part(mount, f"{name}_ear{side}", (18.5 * side, 0, 13), (.5, 4, 13), mass=1.6 * g)
        _part(mount, f"{name}_pivot{side}", (18.5 * side, 0, PIVOT), (4, .5), BLACK, (1, 0, 0), mass=.25 * g)
        _part(mount, f"{name}_pin{side}", (19.7 * side, 0, PIVOT), (2.4, .7), METAL, (1, 0, 0), mass=.25 * g)
        _part(head, f"{name}_rear{side}", (15 * side, -5.8, 15 * side), (1.35, .3), METAL, (0, 1, 0))
        for top in (-1, 1):
            _part(head, f"{name}_screw{side}_{top}", (9 * side, 7.9, 9 * top), (1.05, .4), METAL, (0, 1, 0))
    _part(head, name + "_case", (0, 0, 0), type="mesh", mesh="camera_case", mass=20 * g)
    _part(head, name + "_bezel", (0, 6.5, 0), (12.5, 1, 12.5), (.065, .073, .086), mass=2 * g)
    _part(head, name + "_grommet", (0, -6.3, 10), (2.6, .8), BLACK, (0, 1, 0))
    for label, radius, start, end, color, grams in (
        ("barrel", 7.5, 7.5, 14., BLACK, 2.5), ("neck", 6., 14., 17., (.17, .18, .2), 1.),
        ("rim", 8., 17., 25., BLACK, 3.5), ("ring", 5.5, 25., 25.3, METAL, .5),
        ("glass", 4.8, 25.3, 25.5, (.028, .09, .15), .5),
    ):
        _part(head, f"{name}_{label}", (0, (start + end) / 2, 0),
              (radius, (end - start) / 2), color, (0, 1, 0), mass=grams * g)


def _mount(parent, name, position, basis, pitch, holes, mass_g):
    mount = ET.SubElement(parent, "body", name=name + "_mount", pos=_mm(position),
                          xyaxes=_vec(basis[:, :2].T.ravel()))
    head = ET.SubElement(mount, "body", name=name + "_head", pos=_mm((0, 0, PIVOT)),
                         axisangle=_vec((1, 0, 0, -pitch)))
    lens = LENSES[name]
    ET.SubElement(head, "camera", name=name, pos=_mm((0, PUPIL, 0)), xyaxes="1 0 0 0 0 1",
                  fovy=str(lens.fovy), resolution=f"{lens.width} {lens.height}")
    _housing(mount, head, name, holes, mass_g)
    # Inspection views follow the corresponding support, including J6.
    ET.SubElement(mount, "camera", name=name + "_detail", pos=_mm((75, 124, 61)),
                  xyaxes="-.856 .518 0 -.138 -.228 .964", fovy="28")


def attach(root, tool, waist_y, waist_z, mass_g):
    world = root.find("worldbody")
    waist = world.find("body[@name='waist']")
    wrist = world.find(".//body[@name='gripper_fixed']")
    _plate(root.find("asset"))
    _case(root.find("asset"))
    # Short section of the upper 20 mm aluminium profile beside Link0.
    _part(waist, "rail", (-1.3, 115, 33), (10, 45, 8), (.63, .66, .68), mass=0.)
    _part(waist, "channel", (-1.3, 135, 42), (2.8, 10, 1), METAL)
    for side in (-1, 1):
        _part(waist, f"rail_lip{side}", (-1.3 + 6.5 * side, 115, 43), (3.5, 45, 2), (.76, .77, .78), mass=0.)
    a = .196
    frame = np.array([[sin(a), cos(a), 0], [-cos(a), sin(a), 0], [0., 0., 1.]])
    chest = np.array([8., -84., 845.]) - 1000 * np.array([0, waist_y, waist_z])
    _mount(waist, "chest", chest, frame, .289, [(-4.05, -9.5), (4.05, -9.5)], mass_g)

    # Hole centres on gripper_fixed_fixed.stl in the tool basis. Fit the rear
    # arc to both holes, with the bracket offset towards the fingertips.
    a = .056
    frame = np.array([[-sin(a), cos(a), 0.], [0., 0., 1.], [cos(a), sin(a), 0.]])
    bolts = np.array([[31.9, 24., -5.], [31.9, 24., 3.1]])
    foot = bolts.mean(axis=0) + 9.5 * frame[:, 1]
    holes = (bolts - foot) @ frame[:, :2]
    _mount(wrist, "wrist", tool @ foot, tool @ frame, .70, holes, mass_g)
