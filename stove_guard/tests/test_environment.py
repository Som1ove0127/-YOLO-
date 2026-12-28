def test_python_version_is_supported_by_project_environment():
    import sys

    assert sys.version_info >= (3, 10)
