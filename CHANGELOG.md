# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Saved e-mail (`.eml` and `.mbox`) is now indexed: subject, sender, recipients, date, attachment names and the message text, with HTML mail read as text and nothing downloaded. Each message in a mailbox is its own section, so a result points to the right message. A damaged file is reported as an error.
- iPhone HEIC photos (and `.heif` files) can be indexed with the optional `filesonar[heic]` extra.
- Jupyter notebooks (`.ipynb`) are now extracted and indexed: markdown and code cells are kept in order (along with short text outputs), while image and oversized outputs are skipped.
- Rich Text files (`.rtf`) are now extracted and indexed, with control groups and embedded pictures skipped and corrupt files reported as errors.
  
### Fixed

- A long `.mbox` mailbox is now read only until the index has its `max_chunks_per_file` chunks, instead of parsing every message and discarding most of them. The `messages` detail then reads e.g. `messages: 120+`.
- Reading a `.mbox` mailbox no longer makes a second copy of the whole file in memory before the first message: the file is now cut into messages one at a time.
- `filesonar watch` no longer holds about 2 GB of memory while idle. The speech and
  sound models no longer keep onnxruntime's memory arena, and they are unloaded after
  5 minutes without use and loaded again when the next audio or video file comes in.
- Google Drive sync no longer counts a file as moved when only its modified date
  changes and its content and folder are the same; it is reported as unchanged.

## [0.5.0] - 2026-12-02

- `filesonar search` in a terminal shows results in color, with snippets wrapped at word
  boundaries. Piped output and `--json` are unchanged; `NO_COLOR` turns color off.
- The agent skill: when asked only to find a Google Drive file, the agent says where it
  is and offers to send it in the chat or save it to the computer.
- A demo at the top of the README: OpenClaw on WhatsApp using filesonar on mock files
  (`demo/`, with how to make it again).
- Issue templates (including one for searches that missed), a pull request checklist, a
  code of conduct and a "Help wanted" list in the README.
- Listed in the official MCP Registry as `io.github.yacbln/filesonar` (`server.json`);
  each release updates the entry from GitHub Actions.
- The README works on PyPI too: the demo and benchmark links are absolute.

## [0.4.0] - 2026-11-27

- **New default embedding model: `embeddinggemma`** (621 MB). On the benchmark it puts
  the right file first far more often than `nomic-embed-text`, and on a real
  16,000-file index it is better for local files and Google Drive alike. Existing
  installs keep their model until they switch: set `embedding_model =
  "embeddinggemma"`, `ollama pull embeddinggemma`, then `filesonar index --reembed`.
- `filesonar index --reembed`: after changing the embedding model, computes the vectors
  again from the text already indexed. Nothing is read, transcribed or described again,
  so it takes minutes instead of hours. An interrupted run finishes on the next index.
- `max_distance` is now calibrated for each supported model and no longer needs to be
  set; a value an earlier version wrote (0.44) keeps working.
- **Sounds in recordings are recognised** (rain, applause, a dog barking, piano: 527
  everyday sounds), on this computer, with the Audio Spectrogram Transformer (MIT,
  BSD-3-Clause). Recordings without speech can now be found. `filesonar setup`
  downloads the model (90 MB, checked against a fixed checksum) with speech
  recognition. Recordings already indexed are read again once to add their sounds.
- **"Nothing clearly matches."** When the best result shares few of the query's rarer
  words and is not close in meaning either, `search_files` returns it with
  `confidence: "low"` and tells the agent to say the file was not found and offer the
  results only as possibilities, instead of handing over the wrong file with
  confidence. On a real index, no flagged search had the right file first.
  A match far closer in meaning than every other file counts as confident even when it
  shares no words with the query ("renting a flat" for the only lease), and is kept
  even a little past the usual distance cutoff.
- Search now uses what a query says about the file it wants. "photos of the soccer
  game" ranks a photo above a note that mentions soccer (also videos, recordings,
  voice memos, screenshots), and "bank statement for May 2023" ranks the file that
  mentions May 2023 above the May 2024 one. A code in the query (booking reference,
  order or policy number) puts the file containing exactly that code first. All are
  soft boosts; searches without such words rank exactly as before.
- `benchmark/`: about 1,000 realistic personal files and 420 searches, comparing
  file-name, keyword, meaning and hybrid search. See benchmark/README.md.

## [0.3.2] - 2026-11-27

- Search results carry the sending rule themselves (`how_to_send`) and flag files too
  large for a chat (`too_large_for_chat`). Found with a local model that skipped the
  skill and tried to attach a result's original path. The skill description now
  mentions videos and recordings, and sending, so models pick it for those requests.

## [0.3.1] - 2026-11-27

- Files over the chat limit are no longer uploaded without asking. `prepare_file`
  looks for a copy already in the user's Google Drive (read-only, so no approval
  prompt) and returns its link; if there is none, it tells the agent to ask the user
  before calling `share_file`. It returns this as a result rather than an error.

## [0.3.0] - 2026-11-27

- Audio and video: what is said (speech recognition on this computer with
  faster-whisper, offered by `filesonar setup`; time marks like `[1:05]` in results),
  what a video shows (four frames described by the vision model in one call), and
  duration, resolution, recording date, title and artist. Music and noise give no
  made-up transcript: language confidence is checked before transcribing. Recordings are
  read through the open file (never loaded into memory, never followed through a
  symlink) and capped at `media.max_size_mb` and `media.max_minutes`. Without ffmpeg or
  the speech model they are findable by name and read again once those are installed.
  New `kind` filters: `audio` and `video`.
- Google Drive recordings are not downloaded: they are described from Drive's preview
  image and its duration and size; a copy on this computer (same MD5) gives its
  transcript.
- `save_to_computer` downloads a Drive file into `~/Downloads` (`downloads_dir`),
  never overwriting, and returns the local copy instead if there is one.
- `share_file` streams uploads from disk, so it works for large videos (it was limited
  to `max_file_size_mb`); a retried upload sends the whole file again.
- `prepare_file` refuses files over `outbox_max_mb` (50 MB, what chat apps send) and
  says to send a Drive link instead.
- `filesonar setup` checks for ffmpeg, offers speech recognition (installed into
  filesonar's own environment, with `pipx inject` for pipx installs) and offers
  `~/Videos` and `~/Music`; `doctor` reports both; `uninstall` deletes the speech model.

## [0.2.0] - 2026-11-27

- New formats: PowerPoint and LibreOffice Impress slides (`.pptx`, `.odp`; results point
  to the slide, speaker notes included), Excel and LibreOffice Calc sheets (`.xlsx`,
  `.ods`), LibreOffice Writer (`.odt`) and e-books (`.epub`, chapters in reading
  order). They are read with the standard library and `defusedxml`; an archive may not
  unpack to more than 200 MB, and XML with entity declarations is refused.
- Web pages (`.html`) are indexed as the text a reader sees, without markup, scripts or
  styles. Pages indexed by an earlier version are read again once.
- Google Slides are read per slide (results point to the slide) and Google Sheets with
  every sheet, by exporting them as `.pptx` / `.xlsx`; CSV only ever had the first
  sheet. A deck too large for Google's 10 MB export limit falls back to plain text.
  Slides and Sheets already indexed are read again once, on the next full Drive scan.
- Placeholder titles and authors ("Unknown Title", "Untitled") are not indexed.
- `scripts/eval_search.py --same-files-as INDEX` measures two indexes with exactly the
  same queries; `--config` works (it failed with a type error).

## [0.1.1] - 2026-11-27

Found by installing 0.1.0 on fresh Ubuntu 24.04 and 22.04 machines, step by step as
the README says:

- Scans and photos indexed before Tesseract was installed are read again once it is
  (they were never retried, because the files had not changed). The index records
  whether OCR was available for each file; upgrading marks the scans that had no text.
- Python 3.10 is supported, so the stock `pipx` on Ubuntu 22.04 installs filesonar
  (it failed with "No matching distribution found").
- The README says how to get `pipx` and Ollama on a fresh system.
- `filesonar uninstall` undoes setup: stops and removes the service (otherwise it would
  keep restarting after `pipx uninstall`), unregisters from OpenClaw and Claude Code,
  removes the skill and revokes Google Drive access. It keeps the index and settings
  unless asked (`--delete-data`), and then deletes only files filesonar created.
- On a server without a desktop, setup explains how to keep the service running after
  logout (`loginctl enable-linger`).
- Tested on fresh Fedora 45 (Python 3.15) and Arch (Python 3.14); CI covers 3.10 to 3.14.
- `filesonar setup` shows model download progress that only goes up (it restarted at
  0% for each part of the model).

## [0.1.0] - 2026-11-27

First release.

- `filesonar setup` takes a fresh install to a working one: checks Ollama and downloads
  the models, checks Tesseract, writes the config with the folders you choose, connects
  Google Drive if you want, registers with OpenClaw (and installs its skill) and Claude
  Code, installs a systemd user service and starts the first index. Safe to run again;
  it only changes what is missing.
- Index PDFs (text per page, OCR for scanned pages), Word documents, images (vision-model
  captions, OCR, EXIF date and camera) and text files.
- Hybrid search: SQLite FTS5 keywords plus sqlite-vec embeddings, merged with
  reciprocal rank fusion and a relevance cutoff.
- Filters by kind, folder and modification date.
- Incremental indexing with move detection by content hash.
- `filesonar watch` keeps the index current using inotify, with a daily full scan.
- MCP server (`filesonar serve`) with read-only `search_files`, `file_info` and
  `index_status` tools, plus `prepare_file`, which copies an indexed file into an outbox
  folder (OpenClaw's media folder by default) so a chat agent can send it without
  running shell commands. Copies are private and removed after 24 hours.
- Built-in, non-overridable exclusion of keys, credentials and browser data; loopback-only
  model host by default; private index permissions.
- Identical copies of a file (`report (1).pdf`) reuse the existing index entry and are
  shown as one search result with `other_copies`.
- Typing a file name ranks that file first.
- Default exclusions for version control, dependencies, build output and caches apply on
  top of your own patterns; folders where Python packages were installed are skipped.
- Long books and data exports are capped (`max_chunks_per_file`) so they cannot crowd
  out other results; PDF reading stops once that budget is full.
- Robust against real-world files: runaway captions are capped and cleaned, OCR has a
  per-image time limit, truncated images and unusual PNG transparency are handled.
- Files are read once without following symlinks, closing a check-then-read race.
- Google Drive support (opt-in): `filesonar drive login` signs in with your own OAuth
  client; Drive files, Google Docs, Sheets and Slides are indexed locally and kept up to
  date through the Drive change feed (`filesonar watch` polls every `poll_minutes`).
  Files that also exist on this computer are matched by MD5 and never downloaded;
  photos are described from Drive's preview image.
- Search results from Drive carry their Drive folder and a private link; `--source`
  / `source` limits results to `local` or `drive`.
- `share_file` MCP tool: a private Drive link for a laptop file, uploading it to a
  `filesonar` folder only if Drive does not already have it.
- Signing in to Drive again needs no client_secret file: the saved OAuth client is reused.
- `filesonar doctor` warns when Ollama has a model only partly in GPU memory.
- `scripts/eval_search.py` measures search quality on your own index; the fusion
  constant (5) was chosen with it on a real 16,000-file index.
