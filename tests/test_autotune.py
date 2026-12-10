"""Config-only workload preparation and invalid resource pruning."""

import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import autotune  # noqa: E402
from benchmarks.models import MODELS  # noqa: E402


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mode", ("training", "inference", "decode"))
def test_presets_generate_valid_searches(model, mode):
    args, spec = autotune.parse_args(["--model", model, "--mode", mode])
    config = autotune.load_incumbent(spec, args)
    autotune.validate(config)
    assert args.hidden == MODELS[model].hidden
    assert args.top_k == MODELS[model].top_k
    incumbent = dict(config=config, name=autotune.candidate_digest(config))
    for stage in spec["stages"]:
        candidates, _ = autotune.candidates_for(stage, incumbent, spec, args)
        assert candidates[0]["config"] == config
        assert all(autotune.generated_header(c["config"]) for c in candidates)


@pytest.mark.parametrize("fp8", (False, True))
def test_local_prefill_burst_tunes_only_the_requested_precision(fp8):
    args, spec = autotune.parse_args(["--mode", "inference"] + (["--fp8"] if fp8 else []))
    config = autotune.load_incumbent(spec, args)
    candidates, _ = autotune.candidates_for("forward", {"config": config}, spec, args)
    active, other = ("local_fp8", "local") if fp8 else ("local", "local_fp8")
    settings = [c["config"]["v4"] for c in candidates]

    def ratio(v, prefix):
        return v[f"{prefix}_fc1_burst"], v[f"{prefix}_fc2_burst"]

    assert {ratio(v, active) for v in settings} == {(1, 1), (1, 2), (2, 1)}
    assert {ratio(v, other) for v in settings} == {ratio(config["v4"], other)}


def test_custom_shape_topology_and_resource_pruning():
    args, spec = autotune.parse_args([
        "--model", "flash", "--hidden", "2560", "--intermediate", "768",
        "--experts", "384", "--tokens", "262144", "--gpus-per-node", "4",
        "--remotes", "node1", "node2", "--master-addr", "node0", "--jobs", "64",
    ])
    config = autotune.load_incumbent(spec, args)
    autotune.validate(config)
    assert config["backward"]["dab_tile_n"] == 128
    assert args.tokens == [262144] and args.jobs == 64
    spec = copy.deepcopy(spec)
    spec["probe"] = {"variants": [{
        "forward.static_v4_fc1_stages": 6, "forward.static_v4_fc2_stages": 6,
    }]}
    candidates, rejected = autotune.candidates_for("probe", {"config": config}, spec, args)
    assert len(candidates) == 1 and len(rejected) == 1


def test_invariant_default_prunes_arithmetic_changes():
    args,spec=autotune.parse_args([])
    assert args.batch_invariant
    config=autotune.load_incumbent(spec,args)
    spec['probe']={'variants':[{'forward.tile_k':128},{'forward.fc1_tile_n':128},
                              {'forward.static_v4_fc1_stages':2, 'forward.static_v4_fc2_stages':2}]}
    candidates,rejected=autotune.candidates_for('probe',dict(config=config),spec,args)
    assert len(candidates)==2 and len(rejected)==2
    assert all('batch-invariant' in r['reason'] for r in rejected)
    spec['batch_invariant']=False
    candidates,rejected=autotune.candidates_for('probe',dict(config=config),spec,args)
    # Resource constraints still apply when arithmetic changes are allowed.
    assert all('batch-invariant' not in r['reason'] for r in rejected)


def test_invariant_initial_override_cannot_bypass_filter():
    args,spec=autotune.parse_args([])
    spec['initial']={'forward':{'tile_k':128}}
    with pytest.raises(autotune.PlanError,match='batch-invariant'):
        autotune.load_incumbent(spec,args)
    args,spec=autotune.parse_args([])
    spec['v4']={'decode_fp8_slices':0}
    with pytest.raises(autotune.PlanError,match='batch-invariant'):
        autotune.load_incumbent(spec,args)


def test_bucket_endpoints_and_fp8_decode():
    bounds=[8192,20480,65536]
    assert autotune.length_bucket(0,bounds)==[0,8192]
    assert autotune.length_bucket(8192,bounds)==[0,8192]
    assert autotune.length_bucket(8193,bounds)==[8193,20480]
    assert autotune.length_bucket(65537,bounds)==[65537,131072]
    args,spec=autotune.parse_args(['--mode','decode','--fp8','--no-batch-invariant'])
    assert not spec['batch_invariant'] and 'v4.decode_fp8_stages' in spec['decode']['axes']


def test_invariance_runs_candidate_and_reference_ring_settings(tmp_path,monkeypatch):
    from types import SimpleNamespace
    args,spec=autotune.parse_args([])
    args.token_interval=[0,8192]
    config=autotune.load_incumbent(spec,args)
    reference=dict(config=config)
    candidate=copy.deepcopy(reference)
    candidate['config']['v4'].update(window_tokens=512,contribution_windows=8)
    compiler=SimpleNamespace(directory=lambda c:tmp_path)
    commands=[]
    def launch(command,**kwargs):
        commands.append(command)
        return SimpleNamespace(wait=lambda:0)
    monkeypatch.setattr(autotune.subprocess,'Popen',launch)
    bench=autotune.Benchmark(args,spec,tmp_path,compiler)
    bench.reference=reference
    bench.invariance(candidate,'ring')
    command=commands[0]
    for flag,value in [('--candidate-ring-tokens','512'),('--candidate-ring-depth','8'),
                       ('--reference-ring-tokens',str(config['v4']['window_tokens'])),
                       ('--reference-ring-depth',str(config['v4']['contribution_windows']))]:
        assert command[command.index(flag)+1]==value


@pytest.mark.parametrize("extra", [[], ["--dry-run", "--precision", "nvfp4"]])
def test_blackwell_uses_dynamic_m(tmp_path, capsys, extra):
    autotune.main(["--arch", "sm100", "--output", str(tmp_path), *extra])
    assert "selects M dynamically" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_sm103_fp8_dry_run_uses_training_search(tmp_path, capsys):
    autotune.main(["--arch", "sm100", "--fp8", "--tokens", "1024", "--dry-run", "--table", str(tmp_path / "tiles.json")])
    command = capsys.readouterr().out
    assert "autotune_sm103_fp8.py" in command and "--tokens 1024" in command
    assert str(tmp_path / "tiles.json") in command
    assert not list(tmp_path.iterdir())
