from importlib.metadata import version

import model_constructor
from model_constructor.version import __version__


def test_public_version_matches_distribution():
    assert model_constructor.__version__ == __version__ == version("model_constructor")
