"""Interactive desktop viewer. Manual input only affects this simulator."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from math import atan, degrees
from queue import SimpleQueue
import time

import cv2
import mujoco as mj
import mujoco.viewer
import numpy as np

from .cameras import DEFAULT_CAMERA_MASS_G, LENSES, render_rgb, renderer_for
from .engine import Twin
from .motion import trajectory
from .scene import HZ

CAMERAS = ("free", "overview", "chest", "wrist", "mounting", "chest_detail", "wrist_detail", "grasp")


def select(view, model, index):
    with view.lock():
        if index == 0:
            view.cam.type = mj.mjtCamera.mjCAMERA_FREE
            mj.mjv_defaultFreeCamera(model, view.cam)
        else:
            view.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            view.cam.fixedcamid = model.camera(CAMERAS[index]).id


def frame_sensor(window, model, previous):
    """Preserve the recorded FOV when the UI panels or window change size."""
    with window.lock():
        rect = window.viewport
        if rect is None or not rect.width or not rect.height:
            return previous
        fixed = window.cam.type == mj.mjtCamera.mjCAMERA_FIXED
        name = model.camera(window.cam.fixedcamid).name if fixed else None
        key = (name, rect.left, rect.bottom, rect.width, rect.height)
        if key == previous:
            return key
        for sensor, lens in LENSES.items():
            model.camera(sensor).fovy[0] = lens.fovy
        bars = []
        if name in LENSES:
            lens = LENSES[name]
            w, h = lens.fit(rect.width, rect.height)
            # Add vertical field of view only in the black margins.
            model.camera(name).fovy[0] = degrees(2 * atan(lens.height * rect.height / (2 * h * lens.focal_px)))
            x, y = (rect.width - w) // 2, (rect.height - h) // 2
            for left, bottom, width, height in ((0, 0, x, h), (x + w, 0, rect.width - x - w, h),
                                                (0, 0, w, y), (0, y + h, w, rect.height - y - h)):
                if width and height:
                    box = mj.MjrRect(rect.left + left, rect.bottom + bottom, width, height)
                    bars.append((box, np.zeros((height, width, 3), dtype=np.uint8)))
    if bars:
        window.set_images(bars)
    else:
        window.clear_images()
    return key


def monitor_images(frame, renderer, data):
    """A simultaneous chest/wrist pair from one physics state in the viewport corner."""
    _, left, bottom, width, height = frame
    unit = min(width // 64, (height - 24) // 18, 25)
    if unit < 1:
        return []
    w, h = 16 * unit, 9 * unit
    images = []
    for row, name in enumerate(LENSES):
        rgb = render_rgb(renderer, data, name)
        image = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if w >= 128:
            cv2.rectangle(image, (0, 0), (60, 20), (20, 32, 44), cv2.FILLED)
            cv2.putText(image, name.upper(), (7, 15), cv2.FONT_HERSHEY_SIMPLEX, .42,
                        (245, 249, 255), 1, cv2.LINE_AA)
        rect = mj.MjrRect(left + width - w - 8, bottom + height - (row + 1) * (h + 8), w, h)
        images.append((rect, image))
    return images


@contextmanager
def monitor_stream(model):
    """Keep at most one dual-camera snapshot in flight, independent of the viewer."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="twin-rgb") as worker:
        # Renderer and OpenGL context stay on one thread. A private model keeps
        # viewport FOV adjustments and interactive edits out of the sensor cameras.
        sensor_model = copy(model)
        snapshot = mj.MjData(sensor_model)
        renderer = worker.submit(renderer_for, sensor_model).result()
        pending = None
        last_tick = -HZ

        def refresh(window, frame, twin, paused, changed):
            nonlocal pending, last_tick
            if changed:
                last_tick = -HZ  # Discard frames from the old viewport or before reset.
            if pending is not None and pending.done():
                images = pending.result()
                pending = None
                if frame and last_tick >= 0:
                    window.set_images(images)
            due = twin.tick - last_tick >= HZ // 10 or (paused and last_tick != twin.tick)
            if frame and pending is None and due:
                mj.mj_copyData(snapshot, sensor_model, twin.data)
                pending = worker.submit(monitor_images, frame, renderer, snapshot)
                last_tick = twin.tick

        try:
            yield refresh
        finally:
            worker.submit(renderer.close).result()


def view(seed=0, arm_sim=None, camera_mass_g=DEFAULT_CAMERA_MASS_G):
    twin = Twin(seed, arm_sim, camera_mass_g=camera_mass_g)
    moves = list(trajectory(twin.kin, twin.layout))
    keys = SimpleQueue()
    paused = manual = False
    phase = "ready"
    monitors = True
    with (monitor_stream(twin.model) as refresh,
          mj.viewer.launch_passive(twin.model, twin.data, key_callback=keys.put,
                                   show_left_ui=False, show_right_ui=True) as window):
        select(window, twin.model, 1)
        frame = None
        deadline = time.monotonic()
        while window.is_running():
            while not keys.empty():
                key = keys.get()
                if ord("0") <= key < ord("0") + len(CAMERAS):
                    select(window, twin.model, key - ord("0"))
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("C"):
                    monitors = not monitors
                    frame = None
                elif key == ord("M"):
                    manual, paused = True, False
                elif key == ord("R"):
                    twin.reset()
                    frame = None
                    paused = manual = False
            # Catch up after short display stalls, still checking every physics
            # step. Limit backlog after a long window drag or system suspend.
            now = time.monotonic()
            if paused or twin.tick == 0:
                deadline = now
            ticks = max(1, min(3, 1 + int((now - deadline) * HZ)))
            deadline = max(now, deadline + ticks / HZ)
            for _ in range(ticks):
                if paused:
                    break
                if manual:
                    phase = "manual"
                    twin.step(twin.data.ctrl.copy())
                elif twin.tick < len(moves):
                    phase, action = moves[twin.tick]
                    twin.step(action)
                else:
                    phase = "success" if twin.result()["success"] else "failed"
                    paused = True
            status = phase.upper() + ("  /  PAUSED" if paused else "")
            peak = max(twin.camera_peak_normal_n.values(), default=0.)
            window.set_texts([(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                               f"LEFT ARM   |   {status}   {twin.time:.2f} s\n"
                               f"Lift {1000 * twin.peak_lift:.1f} mm    Collisions {len(twin.collisions)}"
                               f"    Camera peak {peak:.2f} N",
                               ""),
                              (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                               "0 Free   1 Overview   2 Chest   3 Wrist   4 Mount\n"
                               "5 Chest camera   6 Wrist camera   7 Grasp   C Monitors\n"
                               "Space Pause   R Restart   M Manual controls", "")])
            previous = frame
            frame = frame_sensor(window, twin.model, previous)
            show = monitors and frame and frame[0] in (None, "overview")
            refresh(window, frame if show else None, twin, paused, frame != previous)
            window.sync()
            time.sleep(max(0., deadline - time.monotonic()))
