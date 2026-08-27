from craft_agent.cli import _parser


def test_global_options_work_before_or_after_subcommand() -> None:
    parser = _parser()

    before = parser.parse_args(["--workspace", "/tmp/a", "run", "task"])
    after = parser.parse_args(["run", "task", "--workspace", "/tmp/b"])

    assert before.workspace == "/tmp/a"
    assert after.workspace == "/tmp/b"
    assert before.permission_mode is None


def test_sessions_inherits_global_workspace() -> None:
    args = _parser().parse_args(["--workspace", "/tmp/project", "sessions"])

    assert args.workspace == "/tmp/project"


def test_harness_commands_parse() -> None:
    parser = _parser()

    replay = parser.parse_args(["replay", "session-1", "--json"])
    evaluate = parser.parse_args(["eval", "suite.yaml", "--max-seconds", "60"])

    assert replay.command == "replay"
    assert replay.json is True
    assert evaluate.command == "eval"
    assert evaluate.max_seconds == 60
