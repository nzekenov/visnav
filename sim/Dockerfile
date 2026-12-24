# PX4 v1.18 + Gazebo Harmonic, plus what the flight recorder needs.
FROM px4io/px4-sitl-gazebo:v1.18.0
RUN apt-get update && apt-get install -y --no-install-recommends python3-numpy python3-pil \
    && rm -rf /var/lib/apt/lists/*
# Gazebo reports the magnetic field in a left-handed frame, and PX4's bridge converts it wrongly
# when the drone tilts: heading errors of 10-20 degrees. Remove that sensor and use PX4's own
# compass simulation instead (SENS_EN_MAGSIM, set in simulator.py).
RUN python3 -c "import re,pathlib; \
p=pathlib.Path('/opt/px4-gazebo/share/gz/models/x500_base/model.sdf'); s=p.read_text(); \
s,n=re.subn(r'<sensor name=\"magnetometer_sensor\".*?</sensor>','',s,flags=re.S); assert n==1; p.write_text(s)"
