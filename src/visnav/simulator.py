"""Start and stop the PX4 + Gazebo container."""

import glob
import os
import subprocess
import time
from pathlib import Path

from visnav.area import ROOT, Area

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


# PX4 settings applied at start-up, in every flight including the baselines.
PARAMS = {
    "SENS_EN_MAGSIM": 1,  # PX4's own compass simulation; see sim/Dockerfile
    # With the defaults one noisy compass reading makes PX4 ignore the compass until the next hard
    # acceleration, and heading drifts by 5-15 degrees. Without GPS the compass must stay in use.
    "EKF2_HEAD_NOISE": 0.6,
    "EKF2_MAG_ACCLIM": 0.0,
}


class Simulator:
    def __init__(self, area: Area, run_dir: Path, speed: float = 1.0, wind=(0.0, 0.0),
                 instance: int = 0, params: dict | None = None):  # fmt: skip
        self.area, self.run_dir, self.speed, self.wind = area, run_dir, speed, wind
        self.instance, self.params = instance, {**PARAMS, **(params or {})}
        self.name = f"visnav-sim-{instance}"
        self.gcs_port = 14550 + instance  # PX4 numbers its system id and other ports itself

    def __enter__(self):
        a, px4 = self.area, "/opt/px4-gazebo/share/gz"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        calm = "<linear_velocity>0 0 0</linear_velocity>"
        sdf = (a.dir / f"{a.name}.sdf").read_text()
        if calm not in sdf:
            raise RuntimeError("world has no wind entry; rebuild it")
        windy = calm.replace("0 0 0", f"{self.wind[0]} {self.wind[1]} 0")
        world = self.run_dir.resolve() / "world.sdf"
        world.write_text(sdf.replace(calm, windy))
        cmd = ["docker", "run", "-d", "--rm", "--name", self.name, "--network", "host", *gpu_args()]
        cmd += ["-e", "HEADLESS=1", "-e", f"GZ_PARTITION={self.name}"]
        cmd += ["-e", "PX4_SIM_MODEL=gz_x500_mono_cam_down"]
        for k, v in self.params.items():
            cmd += ["-e", f"PX4_PARAM_{k}={v}"]
        cmd += ["-e", f"PX4_GZ_WORLD={a.name}", "-e", f"PX4_SIM_SPEED_FACTOR={self.speed}"]
        cmd += ["-v", f"{world}:{px4}/worlds/{a.name}.sdf:ro"]
        cmd += ["-v", f"{a.dir}/{a.name}_terrain:{px4}/models/{a.name}_terrain:ro"]
        cmd += ["-v", f"{ROOT}/sim:/visnav:ro", "-v", f"{self.run_dir.resolve()}:/run_out"]
        rc = "/opt/px4-gazebo/etc/init.d-posix/px4-rc.mavlink"
        start = (
            f"sed -i 's/^mavlink start -x -u $udp_gcs_port_local/& -o {self.gcs_port}/' {rc} && "
            f"exec /opt/px4-gazebo/bin/px4-entrypoint.sh -d -i {self.instance}"
        )
        subprocess.run([*cmd, "--entrypoint", "sh", IMAGE, "-c", start], check=True, stdout=subprocess.DEVNULL)
        return self

    def record(self) -> None:
        user = f"{os.getuid()}:{os.getgid()}"
        subprocess.run(
            ["docker", "exec", "-d", "-u", user, "-e", "HOME=/tmp", "-e", "FRAME_PERIOD=0.2"]
            + ["-e", f"MODEL=x500_mono_cam_down_{self.instance}", self.name]
            + ["sh", "-c", "python3 /visnav/record.py /run_out 2>/run_out/record.err"],
            check=True,
        )

    def __exit__(self, *_):
        find = "find / -name '*.ulg' -not -path '/proc/*' 2>/dev/null | head -1 | xargs cat"
        with open(self.run_dir / "px4.ulg", "wb") as f:
            subprocess.run(["docker", "exec", self.name, "sh", "-c", find], check=False, stdout=f)
        with open(self.run_dir / "px4.log", "w") as f:
            subprocess.run(["docker", "logs", self.name], check=False, stdout=f, stderr=subprocess.STDOUT)
        subprocess.run(["docker", "stop", "-t", "5", self.name], check=False, stdout=subprocess.DEVNULL)
        time.sleep(1)
