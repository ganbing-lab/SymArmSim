"""Convex contact patches cut from the actual stepped finger surfaces."""
from xml.etree import ElementTree as ET

import numpy as np


# Measurements in mm along each CAD finger, from palm to tip. At 0.19114 rad
# the moving finger's treads lie parallel to the fixed finger's treads.
FINGERS = (
    ("gripper_fixed", "gripper_fixed_1", "gripper_fixed_fixed", 0.,
     (45.55035, 53.6159, 73.2706, 92.9253, 102.9253)),
    ("gripper_moving", "gripper_moving_2", "gripper_moving_moving", .1911385,
     (13.712, 22.0007, 62.0007, 72.0007)),
)


def _sections(source, direction, cuts):
    """Slice binary STL triangles in link coordinates. Include long edges crossing a cut."""
    record = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    faces = np.frombuffer(source, record, offset=84)["vertices"].astype(float)
    if len(faces) != int.from_bytes(source[80:84], "little") or not np.isfinite(faces).all():
        raise ValueError("expected a binary Arm-Sim finger STL in metres")
    vertices = faces.reshape(-1, 3)
    ends = np.roll(faces, 1, axis=1).reshape(-1, 3)
    start, end = vertices @ direction * 1000, ends @ direction * 1000

    def cross(x):
        # Sample just inside this tread to avoid taking the neighbouring
        # tread's projecting corner at the shared boundary.
        mask = (start < x) & (end >= x)
        frac = (x - start[mask]) / (end[mask] - start[mask])
        return vertices[mask] + frac[:, None] * (ends[mask] - vertices[mask])

    for lo, hi in zip(cuts, (*cuts[1:], start.max() + 1), strict=True):
        left, right = lo + .002, hi - .002
        inside = vertices[(start >= left) & (start <= right)]
        cloud = np.vstack((cross(left), inside, cross(right)))
        if len(inside) < 4:
            raise ValueError(f"finger mesh does not match the expected {lo:g}–{hi:g} mm section")
        yield np.unique(cloud.round(7), axis=0)


def finger_contacts(root, folder, basis, *, detailed):
    """Retain the source inertia. Only the segmented geometry can transmit contact."""
    asset = root.find("asset")
    for jaw, old, visual, angle, cuts in FINGERS:
        body = root.find(f".//body[@name='{jaw}']")
        envelope = body.find(f"geom[@name='{old}']")
        envelope.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0")
        stl = (folder / "meshes" / f"{visual}.stl").read_bytes()
        axis = basis @ [np.cos(angle), 0, -np.sin(angle)]
        for index, points in enumerate(_sections(stl, axis, cuts)):
            name = f"{jaw}_tread_{index}"
            ET.SubElement(asset, "mesh", name=name, inertia="convex",
                          vertex=" ".join(f"{x:.7f}" for x in points.ravel()))
            shape = ET.SubElement(body, "geom", {"class": "envelope"}, name=name, mesh=name,
                                  mass="0", material=envelope.attrib["material"])
            if detailed:
                shape.set("rgba", "0 0 0 0")
