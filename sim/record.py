"""Runs inside the simulator container: saves true poses and camera frames.

poses.csv   sim time [s], x, y, z [m, east/north/up], quaternion w, x, y, z
frames/     <sim time in ms>.jpg
"""

import os
import signal
import sys
import time

from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node
from PIL import Image as Pil

WORLD, MODEL = "astana", os.environ["MODEL"]
FRAME_PERIOD = float(os.environ.get("FRAME_PERIOD", "0.5"))
out = sys.argv[1]
os.makedirs(f"{out}/frames", exist_ok=True)
poses = open(f"{out}/poses.csv", "w", buffering=1)
poses.write("t,x,y,z,qw,qx,qy,qz\n")
last = {"pose": -1.0, "frame": -1.0}
running = True


def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9


def on_pose(msg):
    t = stamp(msg)
    if t - last["pose"] < 0.019:
        return
    for p in msg.pose:
        if p.name == MODEL:
            last["pose"] = t
            a, q = p.position, p.orientation
            poses.write(f"{t:.3f},{a.x:.4f},{a.y:.4f},{a.z:.4f},{q.w:.6f},{q.x:.6f},{q.y:.6f},{q.z:.6f}\n")
            return


def on_image(msg):
    t = stamp(msg)
    if t - last["frame"] < FRAME_PERIOD - 0.005:
        return
    last["frame"] = t
    img = Pil.frombytes("RGB", (msg.width, msg.height), msg.data)
    name = f"{out}/frames/{round(t * 1000):08d}"
    img.save(f"{name}.tmp", format="JPEG", quality=88)
    os.rename(f"{name}.tmp", f"{name}.jpg")  # readers never see half a file


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
node = Node()
node.subscribe(Pose_V, f"/world/{WORLD}/dynamic_pose/info", on_pose)
node.subscribe(Image, f"/world/{WORLD}/model/{MODEL}/link/camera_link/sensor/camera/image", on_image)
while running:
    time.sleep(0.2)
