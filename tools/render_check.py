"""Render the home pose from the MuJoCo free camera without a GUI window."""
from pathlib import Path
import struct
import sys
import zlib

import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulate import ROOT, load


def chunk(name, data):
    return (struct.pack('>I', len(data)) + name + data
            + struct.pack('>I', zlib.crc32(name + data)))


def render():
    model, data = load()
    width, height = 960, 640
    with mj.Renderer(model, height=height, width=width) as renderer:
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, cam)
        renderer.update_scene(data, camera=cam)
        pixels = renderer.render()
        header = struct.pack('>2I5B', width, height, 8, 2, 0, 0, 0)
        raw = b''.join(b'\0' + line.tobytes() for line in pixels)
        (ROOT / 'preview.png').write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                           + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


if __name__ == '__main__':
    render()
