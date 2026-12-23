# Headless test of ToF-Camera-Calibration (IROS 2025) on a synthetic target.
# The repository has no recorded data, so the camera and ToF frames are generated
# (docker/stand_ins); the calibration code that processes them is the authors'.
#
#   docker build -t osrr/tianyou-nottingham__tof-camera-calibration:demo .
#   docker run --rm osrr/tianyou-nottingham__tof-camera-calibration:demo
#
# Options: append `python docker/run_demo.py --seed 1 --noise 0 --compare-fits`.
# To keep the files, mount a folder and set DEMO_OUT to it.
FROM python:3.11-slim-bookworm

RUN pip install --no-cache-dir \
        numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.2 h5py==3.11.0 \
        scikit-learn==1.5.2 opencv-python-headless==4.10.0.84

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
COPY . /app
RUN useradd --create-home --uid 1001 demo
USER demo
CMD ["python", "docker/run_demo.py", "--compare-fits", "--repairs"]
