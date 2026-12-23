import os

# Small hosts (Render free: 512 MB, shared CPU): keep BLAS/OpenMP from spawning a thread per core.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from app import app
from automl import keepalive

keepalive.start()   # no-op unless running on Render (RENDER_EXTERNAL_URL set)

if __name__ == "__main__":
    app.run()
