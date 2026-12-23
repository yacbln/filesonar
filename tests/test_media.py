"""Audio and video. Test recordings are made with ffmpeg (a test pattern and a tone);
speech recognition is replaced by a stand-in, since the real model is an optional
extra. tests/test_integration.py runs the real one when it is installed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import FakeCaptioner, FakeEmbedder

from filesonar import media
from filesonar.db import Database
from filesonar.extract import ExtractionError, extract_media, open_regular_file
from filesonar.indexer import Indexer
from filesonar.media import Transcript

needs_ffmpeg = pytest.mark.skipif(not media.tools_available(), reason="ffmpeg is not installed")


def make(path: Path, *, video=True, audio=True, seconds=2, tags=None, art=False) -> Path:
    """A small recording: colour bars and/or a 440 Hz tone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    if video:
        cmd += ["-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    if art:
        cover = path.with_suffix(".png")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
             "color=c=red:size=64x64", "-frames:v", "1", str(cover)],
            check=True,
        )  # fmt: skip
        cmd += ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-disposition:v", "attached_pic"]
    for key, value in (tags or {}).items():
        cmd += ["-metadata", f"{key}={value}"]
    if path.suffix == ".mp4":
        cmd += ["-pix_fmt", "yuv420p"] if video else []
    cmd += ["-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


class FakeTranscriber:
    name = "fake-speech"

    def __init__(self, parts=((0.0, "hello from the birthday party"),), available=True):
        self.parts = list(parts)
        self._available = available
        self.calls = 0

    def available(self):
        return self._available

    def transcribe(self, samples):
        self.calls += 1
        assert len(samples) > 0  # real decoded sound reached the model
        return Transcript("en" if self.parts else None, self.parts)


class FakeTagger:
    name = "fake-sounds"

    def __init__(self, labels=("Rain", "Thunder"), available=True):
        self.labels = list(labels)
        self._available = available

    def available(self):
        return self._available

    def tag(self, samples):
        assert len(samples) > 0
        return self.labels


@pytest.fixture
def media_indexer(cfg, db, embedder):
    def build(transcriber=None, captioner=None, tagger=None, **media_cfg):
        config = cfg
        if media_cfg:
            from dataclasses import replace

            config = replace(cfg, media=replace(cfg.media, **media_cfg))
        return Indexer(
            config, db, embedder, captioner or FakeCaptioner(), None, transcriber,
            tagger=tagger or FakeTagger(),
        )  # fmt: skip

    return build


def chunks(db, name):
    return [
        (r["source"], r["text"])
        for r in db.conn.execute(
            "SELECT c.source, c.text FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.name = ? ORDER BY c.ordinal",
            (name,),
        )
    ]


def row(db, name):
    return db.conn.execute("SELECT * FROM files WHERE name = ?", (name,)).fetchone()


# -- probing and helpers -------------------------------------------------------------


@needs_ffmpeg
def test_probe_reads_streams_size_and_tags(tmp_path):
    p = make(
        tmp_path / "v.mp4", tags={"title": "Birthday", "creation_time": "2024-06-01T10:00:00Z"}
    )
    fd, _ = open_regular_file(p, 10**9)
    try:
        info = media.probe(fd)
    finally:
        import os

        os.close(fd)
    assert info.has_video and info.has_audio and (info.width, info.height) == (320, 240)
    assert 1.5 < info.duration < 2.5
    assert info.tags["title"] == "Birthday" and info.created == "2024-06-01"


@needs_ffmpeg
def test_album_art_is_not_a_video(tmp_path):
    p = make(tmp_path / "song.mp3", video=False, art=True, tags={"artist": "Fairuz"})
    fd, _ = open_regular_file(p, 10**9)
    info = media.probe(fd)
    assert info.has_audio and not info.has_video


def test_transcript_has_time_marks():
    t = Transcript("en", [(0.0, "hello"), (30.0, "still the first minute"), (65.0, "later")])
    assert media.transcript_text(t) == "[0:00] hello still the first minute \n[1:05] later"


def test_frame_times_avoid_start_and_end():
    assert media.frame_times(100, 4) == [12.5, 37.5, 62.5, 87.5]
    assert media.frame_times(0, 4) == [0.0] and media.frame_times(50, 0) == []


@pytest.mark.parametrize(("seconds", "text"), [(5, "0:05"), (65, "1:05"), (3725, "1:02:05")])
def test_duration_text(seconds, text):
    assert media.duration_text(seconds) == text


# -- indexing ----------------------------------------------------------------------------


@needs_ffmpeg
def test_video_with_speech_and_frames(home, db, media_indexer):
    make(home / "party.mp4")
    speech, vision = FakeTranscriber(), FakeCaptioner("children around a birthday cake")
    report = media_indexer(speech, vision).run()
    assert report.added == 1 and report.failed == 0
    got = chunks(db, "party.mp4")
    assert ("speech", "[0:00] hello from the birthday party") in got
    assert ("caption", "children around a birthday cake") in got
    r = row(db, "party.mp4")
    assert r["kind"] == "video" and r["captioned"] and r["ocr"]
    assert r["details"].startswith("duration: 0:02") and "size: 320x240" in r["details"]
    assert "language: en" in r["details"]
    assert media_indexer(speech, vision).run().unchanged == 1  # settled


@needs_ffmpeg
def test_silent_video_is_described_and_says_so(home, db, media_indexer):
    make(home / "kittens.webm", audio=False)
    speech = FakeTranscriber()
    media_indexer(speech).run()
    assert speech.calls == 0
    assert "no sound" in row(db, "kittens.webm")["details"]


@needs_ffmpeg
def test_music_is_found_by_its_tags_not_by_made_up_words(home, db, media_indexer):
    make(home / "track.mp3", video=False, tags={"title": "Ya Rayah", "artist": "Dahmane"})
    # The speech model heard no words; the sound model hears music and a guitar.
    media_indexer(FakeTranscriber(parts=[]), tagger=FakeTagger(["Music", "Guitar"])).run()
    r = row(db, "track.mp3")
    assert r["kind"] == "audio"
    assert "title: Ya Rayah" in r["details"] and "artist: Dahmane" in r["details"]
    got = chunks(db, "track.mp3")
    assert ("sound", "sounds: music, guitar") in got
    assert not [c for c in got if c[0] == "speech"]


@needs_ffmpeg
def test_recordings_are_found_by_their_sounds(home, db, embedder, media_indexer):
    make(home / "Audio 3.m4a", video=False)
    media_indexer(FakeTranscriber(parts=[]), tagger=FakeTagger(["Rain", "Thunder"])).run()
    from filesonar.search import Searcher

    hits = Searcher(db, embedder).search("recording of rain")
    assert hits and hits[0].name == "Audio 3.m4a" and hits[0].matched_in == "sound"


@needs_ffmpeg
def test_sound_model_set_up_later_reads_recordings_again(home, db, media_indexer):
    make(home / "storm.m4a", video=False)
    speech = FakeTranscriber(parts=[])
    media_indexer(speech, tagger=FakeTagger(available=False)).run()
    assert not row(db, "storm.m4a")["ocr"]  # not fully read yet
    report = media_indexer(speech, tagger=FakeTagger(["Thunderstorm"])).run()
    assert report.updated == 1
    assert ("sound", "sounds: thunderstorm") in chunks(db, "storm.m4a")


@needs_ffmpeg
def test_sound_only_mp4_is_not_read_again_and_again(home, db, media_indexer):
    make(home / "voice-note.mp4", video=False)
    vision = FakeCaptioner()
    first = media_indexer(FakeTranscriber(), vision).run()
    assert first.added == 1 and vision.calls == 0
    assert media_indexer(FakeTranscriber(), vision).run().unchanged == 1


def test_without_ffmpeg_recordings_are_findable_by_name_then_read_later(
    home, db, media_indexer, monkeypatch
):
    if not media.tools_available():
        pytest.skip("needs ffmpeg for the second half")
    make(home / "wedding speech.mp4")
    monkeypatch.setattr(media, "tools_available", lambda: False)
    assert media_indexer(FakeTranscriber()).run().added == 1
    r = row(db, "wedding speech.mp4")
    assert r["ocr"] == 0 and chunks(db, "wedding speech.mp4") == [("metadata", "wedding speech")]
    assert media_indexer(FakeTranscriber()).run().unchanged == 1  # nothing to do yet

    monkeypatch.undo()  # ffmpeg is installed now
    assert media_indexer(FakeTranscriber()).run().updated == 1
    assert ("speech", "[0:00] hello from the birthday party") in chunks(db, "wedding speech.mp4")
    assert media_indexer(FakeTranscriber()).run().unchanged == 1


@needs_ffmpeg
def test_speech_set_up_later_reads_recordings_again(home, db, media_indexer):
    make(home / "memo.m4a", video=False)
    assert media_indexer(FakeTranscriber(available=False)).run().added == 1
    assert row(db, "memo.m4a")["ocr"] == 0
    assert media_indexer(FakeTranscriber()).run().updated == 1
    assert row(db, "memo.m4a")["ocr"] == 1


@needs_ffmpeg
def test_vision_model_installed_later_describes_videos(home, db, media_indexer):
    make(home / "clip.mkv")
    media_indexer(FakeTranscriber(), FakeCaptioner(available=False)).run()
    assert row(db, "clip.mkv")["captioned"] == 0
    assert media_indexer(FakeTranscriber(), FakeCaptioner()).run().updated == 1
    assert row(db, "clip.mkv")["captioned"] == 1


@needs_ffmpeg
def test_crashing_speech_model_costs_only_the_transcript(home, db, media_indexer):
    class Broken(FakeTranscriber):
        def transcribe(self, samples):
            raise RuntimeError("CUDA out of memory")

    make(home / "a.mp4")
    report = media_indexer(Broken()).run()
    assert report.added == 1 and report.failed == 0
    assert ("caption", "a photo of a red bicycle parked by a lake") in chunks(db, "a.mp4")


@needs_ffmpeg
def test_damaged_recording_is_an_error_not_a_crash(home, db, media_indexer):
    (home / "broken.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42 not really a video")
    report = media_indexer(FakeTranscriber()).run()
    assert report.failed == 1 and row(db, "broken.mp4")["status"] == "error"


def test_recordings_over_the_size_limit_are_skipped(home, db, media_indexer):
    (home / "huge.mp4").write_bytes(b"\x00" * 2_000_000)
    report = media_indexer(FakeTranscriber(), max_size_mb=1).run()
    assert report.skipped == 1 and row(db, "huge.mp4") is None


def test_media_can_be_turned_off(home, db, media_indexer):
    (home / "a.mp3").write_bytes(b"ID3 fake")
    assert media_indexer(FakeTranscriber(), enabled=False).run().scanned == 0


@needs_ffmpeg
def test_extract_media_reads_the_open_file_not_the_name(tmp_path):
    """The descriptor is what ffmpeg reads: replacing the file afterwards changes nothing."""
    p = make(tmp_path / "a.mp4", seconds=1)
    fd, _ = open_regular_file(p, 10**9)
    shutil.move(p, tmp_path / "moved.mp4")
    p.write_bytes(b"something else entirely")
    from filesonar.config import MediaConfig

    out = extract_media(p, fd, MediaConfig(), FakeCaptioner(), FakeTranscriber())
    assert "size: 320x240" in out.details


def test_extract_media_reports_unreadable_files(tmp_path):
    if not media.tools_available():
        pytest.skip("ffmpeg is not installed")
    from filesonar.config import MediaConfig

    p = tmp_path / "x.mp4"
    p.write_bytes(b"junk")
    fd, _ = open_regular_file(p, 10**9)
    with pytest.raises(ExtractionError):
        extract_media(p, fd, MediaConfig(), None, None)


# -- the real speech model's filters, with a stand-in model ------------------------------


class _Seg:
    def __init__(self, start, text, no_speech=0.1, logprob=-0.3):
        self.start, self.text, self.no_speech_prob, self.avg_logprob = (
            start,
            text,
            no_speech,
            logprob,
        )


class _Info:
    def __init__(self, language="en", probability=0.95):
        self.language, self.language_probability = language, probability


def whisper_with(monkeypatch, segments, info):
    np = pytest.importorskip("numpy")  # comes with the speech-recognition extra

    t = media.WhisperTranscriber("base", Path("/nonexistent"))

    class Model:
        def transcribe(self, samples, **kw):
            return iter(segments), info

    monkeypatch.setattr(t, "_load", lambda download: Model())
    return t, np.zeros(media.SAMPLE_RATE * 5, dtype="float32")


def test_whisper_drops_unsure_segments(monkeypatch):
    t, samples = whisper_with(
        monkeypatch,
        [_Seg(0, " hello "), _Seg(3, "noise", no_speech=0.9), _Seg(6, "mumble", logprob=-2.0)],
        _Info(),
    )
    assert t.transcribe(samples).parts == [(0, "hello")]


def test_whisper_skips_music_without_transcribing_it(monkeypatch):
    consumed = []

    def lazy():
        consumed.append(True)
        yield _Seg(0, "la la la")

    t, samples = whisper_with(monkeypatch, lazy(), _Info("ar", 0.31))
    out = t.transcribe(samples)
    assert out.parts == [] and out.language is None and not consumed


def test_whisper_never_downloads_while_indexing(monkeypatch, tmp_path):
    seen = {}

    class Fake:
        def __init__(self, *a, **kw):
            seen.update(kw)
            raise OSError("not downloaded")

    import sys
    import types

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    t = media.WhisperTranscriber("base", tmp_path)
    assert t.available() is False
    assert seen["local_files_only"] is True and seen["download_root"] == str(tmp_path)


def test_idle_speech_model_is_freed_and_comes_back_when_needed(monkeypatch, tmp_path):
    loads = []

    class Fake:
        def __init__(self, *a, **kw):
            loads.append(kw)

        def transcribe(self, samples, **kw):
            return iter([_Seg(0, "hello")]), _Info()

    import sys
    import types

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    clock = [1000.0]
    monkeypatch.setattr(media.time, "monotonic", lambda: clock[0])
    t = media.WhisperTranscriber("base", tmp_path)
    samples = __import__("numpy").zeros(media.SAMPLE_RATE * 5, dtype="float32")
    assert t.transcribe(samples).parts == [(0, "hello")] and len(loads) == 1

    clock[0] += 60
    assert t.unload_if_idle(300) is False  # used a minute ago: kept
    clock[0] += 300
    assert t.unload_if_idle(300) is True and t._model is None
    assert t.unload_if_idle(300) is False  # nothing left to free

    assert t.transcribe(samples).parts == [(0, "hello")] and len(loads) == 2


def test_indexer_frees_idle_models_but_keeps_them_available(cfg, db, embedder):
    class Model:
        name = "fake"

        def __init__(self):
            self.loaded = True

        def unload_if_idle(self, idle_seconds):
            was, self.loaded = self.loaded, False
            return was

    indexer = Indexer(cfg, db, embedder, transcriber=Model(), tagger=Model())
    indexer.unload_idle_models(300)
    assert not indexer.transcriber.loaded and not indexer.tagger.loaded
    indexer.unload_idle_models(300)  # already free: nothing to do


# -- Google Drive ----------------------------------------------------------------------------


def test_drive_videos_are_described_from_their_preview_without_downloading(cfg, embedder, tmp_path):
    from dataclasses import replace

    from fakedrive import FakeDrive
    from samples import photo

    from filesonar.drive_index import DriveIndexer

    dcfg = replace(cfg, drive=replace(cfg.drive, enabled=True))
    db = Database(dcfg.db_path)
    fake = FakeDrive()
    still = photo(tmp_path / "still.jpg").read_bytes()
    f = fake.add(
        "VID_2024.mp4",
        b"\x00" * 64,
        size=str(800 * 1024 * 1024),
        thumbnail=still,
        video={"durationMillis": "95000", "width": 1920, "height": 1080},
    )
    report = DriveIndexer(
        dcfg, db, embedder, fake.client(), FakeCaptioner("a beach at sunset")
    ).sync()
    assert report.added == 1 and f.id not in fake.downloads
    r = db.conn.execute("SELECT * FROM files").fetchone()
    assert r["kind"] == "video" and r["details"] == "duration: 1:35; size: 1920x1080"
    assert r["sha256"].startswith("md5:")
    text = [x[0] for x in db.conn.execute("SELECT text FROM chunks WHERE source = 'caption'")]
    assert text == ["a beach at sunset"]
    db.close()


@needs_ffmpeg
def test_drive_copy_of_a_local_video_gets_its_transcript(cfg, home, embedder):
    from dataclasses import replace

    from fakedrive import FakeDrive

    from filesonar.drive_index import DriveIndexer

    dcfg = replace(cfg, drive=replace(cfg.drive, enabled=True))
    db = Database(dcfg.db_path)
    video = make(home / "toast.mp4")
    Indexer(dcfg, db, embedder, FakeCaptioner(), None, FakeTranscriber()).run()
    fake = FakeDrive()
    f = fake.add("toast.mp4", video.read_bytes())
    DriveIndexer(dcfg, db, FakeEmbedder(), fake.client(), FakeCaptioner()).sync()
    drive_text = [
        r[0]
        for r in db.conn.execute(
            "SELECT c.text FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.origin = 'drive' AND c.source = 'speech'"
        )
    ]
    assert drive_text == ["[0:00] hello from the birthday party"] and f.id not in fake.downloads
    db.close()


def test_sound_filter_bank_covers_the_spectrum():
    np = pytest.importorskip("numpy")
    from filesonar.media import _kaldi_mel_filters

    filters = _kaldi_mel_filters(np)
    assert filters.shape == (128, 257)
    # Like Kaldi's (which the model was trained with), a few of the narrowest low bands
    # fall between two frequency bins and stay empty.
    assert (filters.sum(axis=1) > 0).sum() >= 125
    assert filters[:, 0].sum() == 0  # nothing below 20 Hz


def test_sound_tagger_without_its_model(tmp_path):
    from filesonar.media import SoundTagger

    tagger = SoundTagger(tmp_path)
    assert not tagger.ready()
    assert tagger.tag([0.0] * 16000) == []


def test_sound_model_with_a_wrong_checksum_is_refused(tmp_path, monkeypatch):
    import contextlib

    import filesonar.media as m

    class Response:
        def raise_for_status(self):
            pass

        def iter_bytes(self, size):
            yield b"not the model"

    monkeypatch.setattr("httpx.stream", lambda *a, **kw: contextlib.nullcontext(Response()))
    tagger = m.SoundTagger(tmp_path)
    with pytest.raises(m.MediaError, match="checksum"):
        tagger.download()
    assert not list((tmp_path / "sounds-ast").iterdir())  # nothing half-written is kept


# -- failure cases: no ffmpeg needed; the ffprobe output and subprocess errors are faked ---


def test_probe_rejects_output_that_is_not_json(monkeypatch):
    monkeypatch.setattr(media, "_run", lambda *a, **k: b"not json at all")
    with pytest.raises(media.MediaError, match="unreadable"):
        media.probe(0)


def test_probe_treats_duration_na_as_zero(monkeypatch):
    fake = b'{"format": {"duration": "N/A"}, "streams": []}'
    monkeypatch.setattr(media, "_run", lambda *a, **k: fake)
    assert media.probe(0).duration == 0.0


@pytest.mark.parametrize("created", ["1970-01-01T00:00:00Z", "2024"])
def test_probe_drops_unusable_creation_dates(monkeypatch, created):
    fake = json.dumps({"format": {"tags": {"creation_time": created}}, "streams": []}).encode()
    monkeypatch.setattr(media, "_run", lambda *a, **k: fake)
    assert media.probe(0).created is None


def test_run_reports_a_timeout_as_media_error(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(media.subprocess, "run", timeout)
    with pytest.raises(media.MediaError, match="took longer than"):
        media._run(["ffprobe", "-version"], 0, timeout=5)


def test_run_reports_a_missing_program_as_media_error(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(media.subprocess, "run", missing)
    with pytest.raises(media.MediaError, match="cannot run"):
        media._run(["ffprobe", "-version"], 0, timeout=5)
