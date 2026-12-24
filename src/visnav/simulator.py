"""Start and stop the PX4 + Gazebo container."""

import glob
import os
import subprocess
import time
from pathlib import Path

from visnav.area import ROOT, Area

NAME = "visnav-sim"
IMAGE = "visnav-sim"
LIBS = "/usr/lib/x86_64-linux-gnu"


def gpu_args() -> list[str]:
    """Share the NVIDIA GPU without needing the NVIDIA Container Toolkit."""
    egl = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    args = ["-v", f"{egl}:{egl}:ro"]
    for dev in ("nvidia0", "nvidiactl", "nvidia-modeset", "nvidia-uvm"):
        args += ["--device", f"/dev/{dev}"]
    for lib in glob.glob(f"{LIBS}/lib*nvidia*.so.*") + glob.glob(f"{LIBS}/libcuda.so.*"):
        args += ["-v", f"{os.path.realpath(lib)}:{lib}:ro"]
    return args


class Simulator:
    def __init__(self, area: Area, run_dir: Path, speed: float = 1.0):
        self.area, self.run_dir, self.speed = area, run_dir, speed

    def __enter__(self):
        a, px4 = self.area, "/opt/px4-gazebo/share/gz"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["docker", "run", "-d", "--rm", "--name", NAME, "--network", "host", *gpu_args()]
        cmd += ["-e", "HEADLESS=1", "-e", "GZ_PARTITION=visnav", "-e", "PX4_SIM_MODEL=gz_x500_mono_cam_down"]
        cmd += ["-e", f"PX4_GZ_WORLD={a.name}", "-e", f"PX4_SIM_SPEED_FACTOR={self.speed}"]
        cmd += ["-v", f"{a.dir}/{a.name}.sdf:{px4}/worlds/{a.name}.sdf:ro"]
        cmd += ["-v", f"{a.dir}/{a.name}_terrain:{px4}/models/{a.name}_terrain:ro"]
        cmd += ["-v", f"{ROOT}/sim:/visnav:ro", "-v", f"{self.run_dir.resolve()}:/run_out"]
        subprocess.run([*cmd, IMAGE, "-d"], check=True, stdout=subprocess.DEVNULL)
        return self

    def record(self) -> None:
        user = f"{os.getuid()}:{os.getgid()}"
        subprocess.run(
            ["docker", "exec", "-d", "-u", user, "-e", "HOME=/tmp", NAME]
            + ["sh", "-c", "python3 /visnav/record.py /run_out 2>/run_out/record.err"],
            check=True,
        )

    def __exit__(self, *_):
        find = "find / -name '*.ulg' -not -path '/proc/*' 2>/dev/null | head -1 | xargs cat"
        with open(self.run_dir / "px4.ulg", "wb") as f:
            subprocess.run(["docker", "exec", NAME, "sh", "-c", find], check=False, stdout=f)
        with open(self.run_dir / "px4.log", "w") as f:
            subprocess.run(["docker", "logs", NAME], check=False, stdout=f, stderr=subprocess.STDOUT)
        subprocess.run(["docker", "stop", "-t", "5", NAME], check=False, stdout=subprocess.DEVNULL)
        time.sleep(1)
