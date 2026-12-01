def test_package_imports_and_has_version():
    import entrovamp

    assert isinstance(entrovamp.__version__, str)
    assert entrovamp.__version__.count(".") >= 1
