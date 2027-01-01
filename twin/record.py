"""Stream native RGB video from the simulation clock. No capture device is opened."""
from contextlib import contextmanager, ExitStack

import av
import cv2
import numpy as np

from .cameras import FULL_HD, VIEWS, render_rgb, renderer_for
from .raw import FPS
from .scene import HZ

PREVIEW_SIZE = FULL_HD


def _preview_tile(frame, rgb, name, row):
    w, h = PREVIEW_SIZE[0] // 2, PREVIEW_SIZE[1] // 2
    slot = frame[row * h:(row + 1) * h, w:]
    cv2.resize(rgb, (w, h), dst=slot, interpolation=cv2.INTER_AREA)
    cv2.rectangle(slot, (0, 0), (118, 38), (20, 32, 44), cv2.FILLED)
    cv2.putText(slot, name.upper(), (17, 27), cv2.FONT_HERSHEY_SIMPLEX, .72,
                (245, 249, 255), 2, cv2.LINE_AA)


def _grasp_frame(twin, renderer):
    """Side inspection view. Annotate this frame only, never the sensor feeds."""
    renderer.update_scene(twin.data, camera="grasp")
    frame = np.ascontiguousarray(renderer.render())
    panel = frame[-270:-30, 30:428]
    cv2.addWeighted(panel, .12, np.full_like(panel, (16, 26, 37)), .88, 0, dst=panel)

    def text(label, x, y, size=.69, color=(242, 246, 252)):
        cv2.putText(panel, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    text("NORMAL FORCE", 21, 35)
    text(f"{twin.time:5.2f} s", 282, 35, .64, (191, 209, 222))
    cv2.line(panel, (21, 54), (376, 54), (83, 101, 116))
    for row, (key, label, color) in enumerate((
        ("gripper_fixed", "Fixed jaw", (255, 180, 87)),
        ("gripper_moving", "Moving jaw", (57, 214, 194)),
        ("table", "Table", (233, 210, 168)),
        ("base", "Tray", (109, 175, 255)),
    )):
        y = 89 + row * 43
        cv2.circle(panel, (29, y - 7), 7, color, cv2.FILLED, cv2.LINE_AA)
        text(label, 52, y)
        text(f"{twin.block_normal_n[key]:5.2f} N", 270, y, color=color)
    return frame


@contextmanager
def _mp4(path):
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=FPS)
        codec = stream.cctx
        codec.width, codec.height = PREVIEW_SIZE
        codec.pix_fmt = "yuv420p"
        codec.options = {"crf": "17", "preset": "veryfast"}

        def write(rgb):
            video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))

        yield write
        video.mux(stream.encode())


@contextmanager
def recording(twin, directory, preview_path):
    with renderer_for(twin.model) as renderer, ExitStack() as stack:
        cameras = {name: stack.enter_context(_mp4(directory / f"{name}.mp4")) for name in VIEWS}
        if preview_path:
            preview = stack.enter_context(_mp4(preview_path))
            grasp = stack.enter_context(_mp4(preview_path.with_name("grasp.mp4")))
            frame = np.empty((*PREVIEW_SIZE[::-1], 3), dtype=np.uint8)

        def render():
            if twin.tick % (HZ // FPS):
                return
            for row, (name, write) in enumerate(cameras.items()):
                rgb = render_rgb(renderer, twin.data, name)
                write(rgb)
                if preview_path:
                    _preview_tile(frame, rgb, name, row)
            if preview_path:
                renderer.update_scene(twin.data, camera="overview")
                left = PREVIEW_SIZE[0] // 4
                frame[:, :2 * left] = renderer.render()[:, left:3 * left]
                preview(frame)
                grasp(_grasp_frame(twin, renderer))

        yield render
