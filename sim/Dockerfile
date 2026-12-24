# PX4 v1.18 + Gazebo Harmonic, plus what the flight recorder needs.
FROM px4io/px4-sitl-gazebo:v1.18.0
RUN apt-get update && apt-get install -y --no-install-recommends python3-numpy python3-pil \
    && rm -rf /var/lib/apt/lists/*
