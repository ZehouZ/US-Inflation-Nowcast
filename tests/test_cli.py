import json

from nowcast.cli import main


def test_demo_run_writes_outputs(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "cfg.yaml"
    from nowcast.config import DEFAULT_CONFIG
    cfg.write_text(DEFAULT_CONFIG.read_text().replace('output_dir: "outputs"', f'output_dir: "{tmp_path}"'))
    main(["--config", str(cfg), "--demo", "--model", "bridge", "run"])
    files = list(tmp_path.glob("nowcast_*.json"))
    assert files and (tmp_path / "history.csv").exists()
    payload = json.loads(files[0].read_text())
    assert {r["measure"] for r in payload["nowcast"]} == {"CPI", "Core CPI", "PCE", "Core PCE"}
    assert "Core CPI" in capsys.readouterr().out
