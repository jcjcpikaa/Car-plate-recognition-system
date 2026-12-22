"""GateLog: car plate recognition for a guardhouse visitor log (BCM2013 group project)."""
import os

# The window reads a plate in one thread while another one may load or learn characters. NumPy's own
# calculation threads can crash when that happens, so every calculation uses one thread. The matrices are
# small, so this is not slower. It must be set before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
