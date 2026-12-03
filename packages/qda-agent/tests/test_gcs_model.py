import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from qda_agent import gcs, prepare
from qda_agent.cand0 import Inputs
from qda_agent.config import RunConfig
from qda_agent.configfile import ConfigError

URI = "gs://models/run/ckpt"


@pytest.fixture
def objects(tmp_path, monkeypatch):
    files = {"config.json": ("11", b"{}"), "model.safetensors": ("12", b"weights")}
    copies = []
    monkeypatch.setenv("QDA_CACHE", str(tmp_path / "cache"))

    def cli(command, *args):
        if command == "ls":
            return json.dumps(
                [
                    {
                        "type": "cloud_object",
                        "metadata": {
                            "bucket": "models",
                            "name": f"run/ckpt/{name}",
                            "generation": gen,
                            "size": len(data),
                        },
                    }
                    for name, (gen, data) in files.items()
                ]
            )
        assert command == "cp"
        src, dest = args
        name, gen = src.removeprefix(URI + "/").rsplit("#", 1)
        if gen != files[name][0]:
            raise ValueError("generation unavailable")
        Path(dest).write_bytes(files[name][1])
        copies.append(src)
        return ""

    monkeypatch.setattr(gcs, "_gcloud", cli)
    return files, copies


def config(tmp_path, model, **extra):
    path = tmp_path / "search.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                model=model,
                format="w4a16",
                cards=[0],
                budget_gpu_hours=1,
                run_dir="run",
                contamination="none",
                **extra,
            )
        )
    )
    return path


def test_gcs_search_and_cand0_share_the_frozen_input(tmp_path, objects):
    files, copies = objects
    (tmp_path / "input").mkdir()
    files["additional_chat_templates/chat.jinja"] = ("13", b"nested")
    path = config(
        tmp_path, URI + "/", judge={"anchor": URI}, scheduler={"name": "qsched", "readable": ["input", URI]}
    )
    cfg = RunConfig.load(path)
    local = Path(cfg.model)
    assert cfg.judge.anchor == local
    assert cfg.scheduler.readable == [tmp_path / "input", local]
    assert Inputs.read(path).model == str(local)
    assert (local / "additional_chat_templates/chat.jinja").read_bytes() == b"nested"
    assert len(copies) == len(files)
    files["model.safetensors"] = ("15", b"new weights")
    changed = Path(RunConfig.load(path).model)
    assert changed != local and (local / "model.safetensors").read_bytes() == b"weights"
    assert (changed / "model.safetensors").read_bytes() == b"new weights"


def test_failed_stage_is_retryable_and_concurrent_readers_share_it(objects):
    files, copies = objects
    planned = gcs.ModelSnapshot.inspect(URI)
    files["model.safetensors"] = ("16", b"replaced during download")
    with pytest.raises(ValueError, match="generation unavailable"):
        planned.stage()
    assert not planned.directory.exists()
    assert not list(planned.directory.parent.parent.glob("*.partial"))
    copies.clear()
    current = gcs.ModelSnapshot.inspect(URI)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: current.stage(), range(2)))
    assert results == [current.directory] * 2 and len(copies) == len(files)


def test_prepare_plans_gcs_download_before_fetching_weights(tmp_path, objects):
    _, copies = objects
    p = prepare.Prepare(URI, tmp_path / "prepare")
    (step,) = prepare.plan(p, ("model",))
    assert not copies and step.done() is None
    assert all("#" in cmd[-2] for cmd in step.commands())
    step.run()
    assert step.done() and p.model_dir.is_dir()


def test_local_and_hub_names_keep_existing_resolution(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("non-GCS input tried to contact Cloud Storage")

    monkeypatch.setattr(gcs, "_gcloud", unexpected)
    (tmp_path / "local").mkdir()
    path = config(tmp_path, "local")
    assert RunConfig.load(path).model == str(tmp_path / "local")
    assert RunConfig.load(path, ["model=org/model@revision"]).model == "org/model@revision"


def test_yaml_model_override_and_independent_local_anchor(tmp_path, objects):
    (tmp_path / "original").mkdir()
    path = config(tmp_path, "org/model", judge={"anchor": "original"})
    cfg = RunConfig.load(path, {"model": URI})
    assert Path(cfg.model).is_dir() and cfg.judge.anchor == tmp_path / "original"


def test_programmatic_config_stages_model_without_changing_anchor_default(tmp_path, objects):
    raw = yaml.safe_load(config(tmp_path, URI).read_text())
    cfg = RunConfig.model_validate(raw)
    assert Path(cfg.model).is_dir() and cfg.judge.anchor is None
    assert cfg.scheduler.readable == [Path(cfg.model)]
    assert raw["model"] == URI and "scheduler" not in raw


def test_gcs_index_requires_all_referenced_shards(tmp_path, objects):
    files, _ = objects
    files["model.safetensors.index.json"] = ("20", b'{"weight_map":{"w":"missing.safetensors"}}')
    with pytest.raises(ConfigError, match="missing shard"):
        RunConfig.load(config(tmp_path, URI))


def test_gcs_object_cannot_escape_the_model_dir(tmp_path, objects):
    files, copies = objects
    files["../outside"] = ("19", b"")
    with pytest.raises(ConfigError, match="invalid object path"):
        RunConfig.load(config(tmp_path, URI))
    assert not copies
