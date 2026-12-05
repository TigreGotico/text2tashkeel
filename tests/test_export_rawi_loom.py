import importlib.util
import sys
from pathlib import Path

import pytest

gguf = pytest.importorskip("gguf")
pytest.importorskip("loom_exporter")
pytest.importorskip("coremltools")
pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location(
    "export_rawi_loom", Path(__file__).parents[1] / "tools/loom/export_rawi_loom.py")
export_rawi_loom = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = export_rawi_loom  # dataclasses look the module up by name
spec.loader.exec_module(export_rawi_loom)


def _script(path):
    f = gguf.GGUFReader(str(path)).fields["model.driver_script"]
    return bytes(f.parts[f.data[0]]).decode()


def test_the_rawi_export_projects_the_input_of_each_bilstm_layer(tmp_path):
    out = tmp_path / "rawi.gguf"
    cfg = export_rawi_loom.RawiEnsembleExportConfig(output_path=str(out))
    cfg.quantize = "F32"
    cfg.export()
    graphs = sorted(k.split(".")[-1] for k in gguf.GGUFReader(str(out)).fields if k.startswith("model.graph_topology."))
    assert graphs == sorted(
        [f"{p}_embed" for p in ("v2", "v3")] + ["v2_head", "v3_value"]
        + [f"{p}_lstm_l{n}_{d}" for p in ("v2", "v3") for n in (0, 1) for d in ("input", "fwd", "bwd")])
    script = _script(out)
    assert script.count("loom.run_bi_recurrent_pair_and_retain(") == 4
    assert "loom.run_bi_recurrent_and_retain" not in script
    assert "loom.run_bi_lstm_and_retain" not in script
    assert "gated_logits" in script
