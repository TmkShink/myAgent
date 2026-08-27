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


def test_trae_provider_and_model_catalog_commands_parse() -> None:
    parser = _parser()

    run = parser.parse_args(["run", "task", "--provider", "trae", "--model", "DeepSeek-V4-Flash"])
    models = parser.parse_args(["models", "--provider", "trae", "--json"])

    assert run.provider == "trae"
    assert run.model == "DeepSeek-V4-Flash"
    assert models.command == "models"
    assert models.json is True


def test_web_command_parses_local_server_options() -> None:
    args = _parser().parse_args(
        ["web", "--provider", "trae", "--model", "DeepSeek-V4-Flash", "--port", "9000"]
    )

    assert args.command == "web"
    assert args.host == "127.0.0.1"
    assert args.port == 9000
    assert args.provider == "trae"
