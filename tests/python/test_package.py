"""Packaging smoke test: the installed distribution and the importable package agree."""

import importlib.metadata

import tensortrace


def test_version_matches_distribution_metadata():
    assert tensortrace.__version__ == importlib.metadata.version("tensortrace")


def test_package_is_imported_from_repo_python_dir():
    # Guards against a stale copy of the package shadowing the source tree.
    assert tensortrace.__file__ is not None
    assert tensortrace.__file__.replace("\\", "/").endswith("python/tensortrace/__init__.py")
