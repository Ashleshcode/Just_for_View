def test_package_import():
    import torch

    import synthrad_sct

    assert synthrad_sct.__version__
    assert torch.__version__


def test_model_builds():
    from synthrad_sct.models.registry import build_model

    m = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    assert m.generator is not None and m.discriminator is not None
