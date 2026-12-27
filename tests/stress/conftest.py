"""
Settings of the stress tests
=======
They try a few random cases by default. To try many::

    HYPOTHESIS_PROFILE=stress uv run pytest tests/stress
"""
# tests/stress/conftest.py

import os

from hypothesis import settings

settings.register_profile("default", deadline=None)
settings.register_profile("stress", max_examples=5000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
