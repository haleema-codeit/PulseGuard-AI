"""PhysioGuard analysis modules."""

# Keep the Streamlit/evaluation process predictable on small machines. Users
# can override these values before launching the app.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

