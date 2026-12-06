import json
import os
import stat
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
from conftest import FakeCaptioner, FakeEmbedder, write

from filesonar import cli
from filesonar.db import Database
from filesonar.indexer import Indexer, IndexReport
from filesonar.watcher import watch


@pytest.fixture
def fake_models(monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr(cli, "OllamaEmbedder", lambda client: emb)
    monkeypatch.setattr(cli, "OllamaCaptioner", lambda client: FakeCaptioner())
    return emb


@pytest.fixture
def config_file(tmp_path, home):
    path = tmp_path / "config.toml"
    path.write_text(f'roots = ["{home}"]\ndata_dir = "{tmp_path / "data"}"\n')
    return path


def test_init_writes_private_config_and_refuses_overwrite(tmp_path, capsys):
    path = tmp_path / "cfg/config.toml"
    assert cli.main(["-c", str(path), "init"]) == 0
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert cli.main(["-c", str(path), "init"]) == 1
    nested = tmp_path / "fresh" / "config.toml"
    assert cli.main(["-c", str(nested), "init"]) == 0
    assert stat.S_IMODE(nested.parent.stat().st_mode) == 0o700
    assert cli.main(["-c", str(path), "init", "--force"]) == 0


def test_index_search_status(config_file, home, fake_models, capsys):
    write(home / "visa/application.txt", "Schengen visa application, appointment on May 3.")
    assert cli.main(["-c", str(config_file), "index"]) == 0
    assert "1 added" in capsys.readouterr().out

    assert cli.main(["-c", str(config_file), "search", "visa", "appointment", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits[0]["path"] == str(home / "visa/application.txt")

    assert cli.main(["-c", str(config_file), "search", "visa"]) == 0
    assert "application.txt" in capsys.readouterr().out

    assert cli.main(["-c", str(config_file), "status"]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 1


def test_errors_are_reported_not_raised(tmp_path, config_file, fake_models, capsys):
    assert cli.main(["-c", str(tmp_path / "nope.toml"), "status"]) == 2
    assert "not found" in capsys.readouterr().err
    assert cli.main(["-c", str(config_file), "search", "x", "--after", "soon"]) == 2
    assert "date" in capsys.readouterr().err


def test_watcher_picks_up_changes(home, cfg, db):
    emb = FakeEmbedder()
    indexer = Indexer(cfg, db, emb)
    stop = threading.Event()
    thread = threading.Thread(
        target=watch, args=(indexer,), kwargs={"quiet_seconds": 0.3, "stop": stop}, daemon=True
    )
    # The watcher thread owns `db`. Checking through that same connection from this
    # thread raced with it now and then (sqlite3.InterfaceError inside the watcher),
    # so look the way any other process would: through a connection of our own.
    reader = Database(cfg.db_path)
    thread.start()
    try:
        time.sleep(0.5)
        f = write(home / "new/receipt.txt", "hardware store receipt")
        _wait(lambda: reader.get_file(str(f)) is not None)
        f.rename(home / "new/receipt-2024.txt")
        _wait(
            lambda: (
                reader.get_file(str(home / "new/receipt-2024.txt")) is not None
                and reader.get_file(str(f)) is None
            )
        )
        (home / "new/receipt-2024.txt").unlink()
        _wait(lambda: reader.all_paths() == [])
    finally:
        stop.set()
        thread.join(timeout=10)
        reader.close()
    assert not thread.is_alive()


class _FakeDrive:
    def __init__(self, local, fail=False):
        self.local = local
        self.fail = fail
        self.calls = []

    def sync(self, full):
        self.calls.append(full)
        if self.fail:
            raise httpx.ConnectError("network down")
        return IndexReport()


@contextmanager
def _running_watcher(indexer, **kwargs):
    stop = threading.Event()
    thread = threading.Thread(
        target=watch, args=(indexer,), kwargs={**kwargs, "stop": stop}, daemon=True
    )
    thread.start()
    try:
        yield thread
    finally:
        stop.set()
        thread.join(timeout=10)
        assert not thread.is_alive()


def test_watcher_polls_drive_and_runs_full_scan(indexer):
    drive = _FakeDrive(indexer)
    with _running_watcher(indexer, drive=drive, full_scan_hours=3 / 3600, drive_poll_minutes=0.01):
        _wait(lambda: True in drive.calls)
    assert drive.calls[0] is False
    assert True in drive.calls


def test_watcher_survives_drive_sync_error(home, cfg, db, caplog):
    indexer = Indexer(cfg, db, FakeEmbedder())
    drive = _FakeDrive(indexer, fail=True)
    reader = Database(cfg.db_path)
    try:
        with _running_watcher(indexer, drive=drive, quiet_seconds=0.1) as thread:
            _wait(lambda: "Google Drive sync failed: network down" in caplog.text, timeout=5)
            f = write(home / "after-error.txt", "local file after network error")
            _wait(lambda: reader.get_file(str(f)) is not None, timeout=5)
            assert thread.is_alive()
    finally:
        reader.close()


def test_watcher_logs_missing_folder(tmp_path, make_cfg, db, caplog):
    missing = tmp_path / "missing"
    cfg = make_cfg(roots=[str(missing)])
    indexer = Indexer(cfg, db, FakeEmbedder())
    with _running_watcher(indexer) as thread:
        _wait(lambda: f"not watching missing folder {missing}" in caplog.text, timeout=5)
        assert thread.is_alive()


def _wait(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError("condition not met in time")


def test_doctor_reports_missing_pieces(config_file, monkeypatch, capsys):
    monkeypatch.setattr(cli.OllamaClient, "installed_models", lambda self: set())
    assert cli.main(["-c", str(config_file), "doctor"]) == 1
    out = capsys.readouterr().out
    assert "not reachable" in out and "missing: ollama pull embeddinggemma" in out

    monkeypatch.setattr(
        cli.OllamaClient, "installed_models", lambda self: {"embeddinggemma", "qwen2.5vl:7b"}
    )
    monkeypatch.setattr(cli.OllamaClient, "loaded_models", lambda self: {})
    assert cli.main(["-c", str(config_file), "doctor"]) == 0
    out = capsys.readouterr().out
    assert "embeddinggemma ok" in out and "qwen2.5vl:7b ok" in out
    assert not any(line.endswith(" ") for line in out.splitlines())
    assert "GPU memory" not in out


def test_doctor_warns_about_partly_offloaded_model(config_file, monkeypatch, capsys):
    monkeypatch.setattr(
        cli.OllamaClient, "installed_models", lambda self: {"embeddinggemma", "qwen2.5vl:7b"}
    )
    monkeypatch.setattr(
        cli.OllamaClient,
        "loaded_models",
        lambda self: {"qwen2.5vl:7b": (2_900, 6_200), "embeddinggemma": (400, 400)},
    )
    cli.main(["-c", str(config_file), "doctor"])
    out = capsys.readouterr().out
    assert "qwen2.5vl:7b is only 46% in GPU memory" in out
    assert "ollama stop qwen2.5vl:7b" in out and "embeddinggemma is only" not in out


def test_index_progress_is_quiet_by_default(config_file, home, fake_models, capsys):
    for n in range(120):
        write(home / f"notes/{n}.txt", f"note number {n}")
    assert cli.main(["-c", str(config_file), "index"]) == 0
    err = capsys.readouterr().err
    assert err.count("files read") == 2  # at 50 and 100


class _Out:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def _hits():
    from filesonar.search import Hit

    snippet = "Form W-2 Wage and Tax Statement 2022 Employer: Brightline Logistics " * 3
    local = Hit("/home/sam/a.pdf", "a.pdf", "pdf", 1.0, "2024-01-02", 10, 2, "text", snippet, None)
    drive = Hit("id1", "w2.pdf", "pdf", 0.5, "2023-02-18", 10, None, "ocr", "W-2", None,
                source="drive", location="My Drive/Taxes")  # fmt: skip
    return [local, drive]


def test_search_output_piped_is_plain():
    text = cli.format_hits(_hits(), _Out(tty=False))
    assert "\033[" not in text
    assert text.startswith("1. /home/sam/a.pdf p.2\n   pdf, 2024-01-02, matched in text\n")
    assert "2. Google Drive: My Drive/Taxes/w2.pdf\n" in text


def test_search_output_on_a_terminal_is_colored_and_wrapped(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr("shutil.get_terminal_size", lambda: os.terminal_size((60, 20)))
    text = cli.format_hits(_hits(), _Out(tty=True))
    assert "\033[1m/home/sam/a.pdf p.2\033[0m" in text
    plain = [line for line in text.splitlines() if "\033" not in line]
    assert all(len(line) < 60 and (not line or line.startswith("   ")) for line in plain)
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\033[" not in cli.format_hits(_hits(), _Out(tty=True))


def test_doctor_reports_missing_heic(config_file, monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    monkeypatch.setattr(cli.OllamaClient, "installed_models", lambda self: set())
    monkeypatch.setattr(cli.OllamaClient, "loaded_models", lambda self: {})
    cli.main(["-c", str(config_file), "doctor"])
    assert "pipx inject filesonar pillow-heif" in capsys.readouterr().out
