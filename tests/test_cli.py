import json

import pytest


@pytest.mark.parametrize("command", ["demo", "safety", "profile"])
def test_cli_commands(command, capsys, tmp_path):
    from vla_bridge.cli import main

    args = [command]
    if command == "demo":
        args += ["--trace", str(tmp_path / "trace.json")]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    if command == "demo":
        assert result["success"]
    elif command == "safety":
        assert result["unsafe_interception_rate"] == 1.0
        assert result["benign_false_positive_rate"] == 0.0
    else:
        assert result["end_to_end_p50_ms"] > 0.0
