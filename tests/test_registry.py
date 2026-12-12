import pytest

from pcos_twin.params.registry import ParameterRegistry


def test_every_parameter_has_provenance_and_valid_basis():
    reg = ParameterRegistry.load()
    for p in reg.parameters.values():
        assert p.unit and p.description and p.module
        if p.basis in ("literature", "fallback"):
            assert p.source, f"{p.name} needs a source"


def test_presets_and_unknown_overrides():
    reg = ParameterRegistry.load()
    for name in reg.presets:
        reg.build(name)
    with pytest.raises(KeyError):
        reg.build(None, {"not_a_parameter": 1.0})
    with pytest.raises(KeyError):
        reg.build("no_such_preset")
