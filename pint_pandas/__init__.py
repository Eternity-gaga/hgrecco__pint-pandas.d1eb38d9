import pprint

from .pint_array import PintArray, PintType

try:
    from importlib.metadata import version
except ImportError:
    # Backport for Python < 3.8
    from importlib_metadata import version  # type: ignore

try:  # pragma: no cover
    __version__ = version("pint_pandas")
except Exception:  # pragma: no cover
    # we seem to have a local copy not installed without setuptools
    # so the reported version will be unknown
    __version__ = "unknown"

__all__ = ["PintArray", "PintType", "__version__"]


def show_versions():
    """Print versions of the package and its dependencies."""
    import sys
    import platform
    import pandas
    import pint

    print("\nINSTALLED VERSIONS")
    print("------------------")
    print(f"python: {sys.version}")
    print(f"pint-pandas: {__version__}")
    print(f"pandas: {pandas.__version__}")
    print(f"pint: {pint.__version__}")
    print(f"system: {platform.system()}")
    print(f"release: {platform.release()}")
    print(f"machine: {platform.machine()}")
