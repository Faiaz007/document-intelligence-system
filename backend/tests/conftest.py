"""Point DATA_DIR at a temp folder BEFORE any app module is imported."""

import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="docintel_test_")
os.environ["DATA_DIR"] = _TMP
os.environ.pop("GOOGLE_API_KEY", None)