import pytest
from conftest import FakeCaptioner, needs_tesseract
from PIL import ExifTags, Image
from samples import (
    docx,
    eml,
    encrypted_pdf,
    mbox,
    notebook,
    photo,
    rtf,
    scanned_pdf,
    text_image,
    text_pdf,
)

from filesonar.config import IndexConfig
from filesonar.extract import ExtractionError, extract, kind_for

IX = IndexConfig()


def sources(extraction):
    return {s.source for s in extraction.segments}


def full_text(extraction):
    return "\n".join(s.text for s in extraction.segments)


@pytest.mark.parametrize(
    "name, kind",
    [
        ("a.PDF", "pdf"),
        ("b.docx", "document"),
        ("nb.ipynb", "document"),
        ("mail.EML", "document"),
        ("box.mbox", "document"),
        ("note.RTF", "document"),
        ("c.JPeG", "image"),
        ("d.md", "text"),
        ("e.exe", None),
        ("f", None),
        ("g.doc", None),
    ],
)
def test_kind_for(tmp_path, name, kind):
    assert kind_for(tmp_path / name) == kind


def test_plain_text(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text("# Trip\n\nBook   the ferry to Oran\n\n\n")
    out = extract(p, IX)
    assert out.kind == "text"
    assert full_text(out) == "# Trip\nBook the ferry to Oran"


def test_binary_file_with_text_extension_is_skipped(tmp_path):
    p = tmp_path / "weird.txt"
    p.write_bytes(b"\x7fELF\x00\x00\x01binary")
    assert extract(p, IX).segments == []


def test_invalid_utf8_does_not_crash(tmp_path):
    p = tmp_path / "latin.txt"
    p.write_bytes("café crème".encode("latin-1"))
    assert "caf" in full_text(extract(p, IX))


def test_docx_paragraphs_tables_and_properties(tmp_path):
    p = docx(
        tmp_path / "lease.docx",
        ["Residential lease agreement", "Rent is due monthly"],
        table=[["Tenant", "Landlord"], ["Sam", "Acme Rentals"]],
        title="Lease 2024",
    )
    out = extract(p, IX)
    text = full_text(out)
    assert out.kind == "document"
    assert "Residential lease agreement" in text
    assert "Sam | Acme Rentals" in text
    assert "title: Lease 2024" in out.details


def test_pdf_text_by_page(tmp_path):
    p = text_pdf(
        tmp_path / "policy.pdf",
        [
            "Car insurance policy for a 2019 Toyota Corolla.",
            "Claims must be filed within thirty days of the incident.",
        ],
        title="Auto Policy",
    )
    out = extract(p, IX)
    pages = {s.page: s.text for s in out.segments if s.source == "text"}
    assert "Toyota" in pages[1]
    assert "thirty days" in pages[2]
    assert "title: Auto Policy" in out.details
    assert "pages: 2" in out.details


def test_pdf_page_limit(tmp_path):
    p = text_pdf(
        tmp_path / "long.pdf", [f"This is page number {i} of the book." for i in range(1, 11)]
    )
    out = extract(p, IndexConfig(max_pdf_pages=3))
    assert max(s.page for s in out.segments if s.page) == 3


@needs_tesseract
def test_scanned_pdf_falls_back_to_ocr(tmp_path):
    img = text_image(tmp_path / "scan.png", ["INVOICE 4471", "Total due 312.50 EUR"])
    p = scanned_pdf(tmp_path / "scan.pdf", img)
    out = extract(p, IX)
    ocr = [s for s in out.segments if s.source == "ocr"]
    assert ocr and ocr[0].page == 1
    assert "4471" in ocr[0].text


def test_scanned_pdf_without_ocr_is_empty_not_an_error(tmp_path):
    img = text_image(tmp_path / "scan.png", ["INVOICE 4471"])
    p = scanned_pdf(tmp_path / "scan.pdf", img)
    out = extract(p, IndexConfig(ocr=False))
    assert [s for s in out.segments if s.source != "metadata"] == []


def test_encrypted_pdf_is_not_read(tmp_path):
    out = extract(encrypted_pdf(tmp_path / "locked.pdf"), IX)
    assert out.details == "password protected"
    assert "secret" not in full_text(out)


def test_corrupt_files_raise_extraction_error(tmp_path):
    for name in ("broken.pdf", "broken.docx", "broken.png", "broken.ipynb"), "broken.rtf":
        p = tmp_path / name
        p.write_bytes(b"this is not really a " + name.encode())
        with pytest.raises(ExtractionError):
            extract(p, IX)


@needs_tesseract
def test_image_gets_caption_ocr_and_metadata(tmp_path):
    p = text_image(tmp_path / "shot.png", ["Boarding pass", "Flight AH1052 to Algiers"])
    cap = FakeCaptioner("a screenshot of an airline boarding pass")
    out = extract(p, IX, cap)
    assert out.captioned and cap.calls == 1
    assert sources(out) == {"caption", "ocr", "metadata"}
    assert "AH1052" in full_text(out)
    assert "size: 1200x500" in out.details


def test_image_without_captioner_or_ocr(tmp_path):
    out = extract(photo(tmp_path / "p.jpg"), IndexConfig(ocr=False), None)
    assert not out.captioned
    assert sources(out) == {"metadata"}


def test_unavailable_captioner_is_not_called(tmp_path):
    cap = FakeCaptioner(available=False)
    out = extract(photo(tmp_path / "p.jpg"), IndexConfig(ocr=False), cap)
    assert cap.calls == 0 and not out.captioned


def test_caption_failure_does_not_fail_the_file(tmp_path):
    cap = FakeCaptioner()
    cap.fail = True
    out = extract(photo(tmp_path / "p.jpg"), IndexConfig(ocr=False), cap)
    assert not out.captioned
    assert sources(out) == {"metadata"}


def test_exif_date_and_camera_kept_but_gps_dropped(tmp_path):
    p = photo(
        tmp_path / "IMG_1.jpg",
        exif={
            ExifTags.Base.Make: "Canon",
            ExifTags.Base.Model: "EOS 80D",
            ExifTags.Base.DateTime: "2023:07:14 18:30:00",
        },
    )
    # add GPS info
    with Image.open(p) as im:
        exif = im.getexif()
        exif[ExifTags.IFD.GPSInfo] = {1: "N", 2: (36.0, 45.0, 0.0), 3: "E", 4: (3.0, 3.0, 0.0)}
        im.save(p, exif=exif)
    out = extract(p, IndexConfig(ocr=False))
    assert "taken: 2023-07-14" in out.details
    assert "Canon EOS 80D" in out.details
    assert "36" not in out.details and "gps" not in out.details.lower()


def test_decompression_bomb_is_refused(tmp_path, monkeypatch):
    p = photo(tmp_path / "big.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(ExtractionError, match=r"too large|decompression|exceeds"):
        extract(p, IX)


def test_huge_caption_is_never_sent_full_size(tmp_path):
    seen = {}

    class Recorder(FakeCaptioner):
        def caption(self, image_png):
            import io

            seen["size"] = Image.open(io.BytesIO(image_png)).size
            return "x"

    big = Image.new("RGB", (4000, 3000), "green")
    p = tmp_path / "big.jpg"
    big.save(p)
    extract(p, IndexConfig(ocr=False), Recorder())
    assert max(seen["size"]) == 1024


def test_pdf_reading_stops_once_the_chunk_budget_is_full(tmp_path):
    pages = [f"Page {i}. " + "lorem ipsum dolor sit amet " * 60 for i in range(1, 41)]
    p = text_pdf(tmp_path / "book.pdf", pages)
    out = extract(p, IndexConfig(max_chunks_per_file=2, chunk_chars=1200, chunk_overlap=200))
    read = [s.page for s in out.segments if s.source == "text"]
    assert 1 in read and max(read) < 10


def test_ocr_timeout_keeps_the_rest_of_the_image(tmp_path, monkeypatch):
    import pytesseract

    def slow(*args, **kwargs):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(pytesseract, "image_to_string", slow)
    out = extract(photo(tmp_path / "noisy.jpg"), IX, FakeCaptioner())
    assert out.captioned
    assert {s.source for s in out.segments} == {"caption", "metadata"}


def test_truncated_image_is_indexed_from_what_is_readable(tmp_path):
    full = photo(tmp_path / "full.png")
    cut = tmp_path / "cut.png"
    cut.write_bytes(full.read_bytes()[: int(full.stat().st_size * 0.6)])
    out = extract(cut, IndexConfig(ocr=False), FakeCaptioner())
    assert out.captioned and "size: 640x480" in out.details


def test_rgb_png_with_odd_transparency_entry(tmp_path):
    import zlib

    # A valid 2x2 RGB PNG whose tRNS chunk is malformed for its colour type.
    def chunk(kind, data):
        import struct

        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    import struct

    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 2 for _ in range(2))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"tRNS", b"\x00\x00")
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    p = tmp_path / "AIM.png"
    p.write_bytes(png)
    import PIL

    if int(PIL.__version__.split(".")[0]) < 13:
        # Pillow 12 (the newest for Python 3.10) cannot open this file at all: it is
        # reported as unreadable, like any broken image, and indexing carries on.
        with pytest.raises(ExtractionError, match="unreadable image"):
            extract(p, IndexConfig(ocr=False), FakeCaptioner())
        return
    out = extract(p, IndexConfig(ocr=False), FakeCaptioner())
    assert out.captioned


def test_text_byte_order_mark_is_dropped(tmp_path):
    from filesonar.config import IndexConfig
    from filesonar.extract import extract

    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfcompany: Tovala")
    text = extract(path, IndexConfig()).segments[0].text
    assert text.startswith("company")


@pytest.mark.parametrize(
    ("make", "model", "expected"),
    [
        ("motorola", "motorola edge 2024", "motorola edge 2024"),
        ("HUAWEI", "HUAWEI VNS-L31", "HUAWEI VNS-L31"),
        ("Canon", "EOS R6", "Canon EOS R6"),
        ("Apple\x00", "iPhone 15", "Apple iPhone 15"),
        (None, "Pixel 7", "Pixel 7"),
        (None, None, ""),
    ],
)
def test_camera_name(make, model, expected):
    from filesonar.extract import camera_name

    assert camera_name(make, model) == expected


def test_ipynb_extracts_cells_in_order_and_skips_images_and_huge_outputs(tmp_path):
    p = notebook(
        tmp_path / "analysis.ipynb",
        [
            {
                "cell_type": "markdown",
                "source": ["# Solar Telemetry\n", "Summary of equinox irradiance readings."],
            },
            {
                "cell_type": "code",
                "source": ["def compute_albedo(flux):\n", "    return flux * 0.42\n"],
                "outputs": [
                    {"output_type": "stream", "text": ["albedo=0.42\n"]},
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC",
                            "text/plain": ["<Figure size 640x480>"],
                        },
                    },
                    {
                        "output_type": "stream",
                        "text": ["oversized_noise " * 400],
                    },
                ],
            },
            {
                "cell_type": "raw",
                "source": ["raw cell ignored"],
            },
        ],
    )
    out = extract(p, IX)
    assert out.kind == "document"
    text_segments = [s.text for s in out.segments if s.source == "text"]
    assert len(text_segments) == 2
    assert "Solar Telemetry" in text_segments[0]
    assert "equinox irradiance" in text_segments[0]
    assert "compute_albedo" in text_segments[1]
    assert "albedo=0.42" in text_segments[1]
    combined = full_text(out)
    assert "iVBORw0KGgo" not in combined
    assert "oversized_noise" not in combined
    assert "raw cell ignored" not in combined
    assert "language: python" in out.details


def test_ipynb_rejects_invalid_structure(tmp_path):
    p = tmp_path / "not_a_notebook.ipynb"
    p.write_text('{"metadata": {}}', encoding="utf-8")
    with pytest.raises(ExtractionError, match="cells"):
        extract(p, IX)


def test_ipynb_found_by_markdown_and_code_words(home, indexer, db, embedder):
    from filesonar.search import Searcher

    notebook(
        home / "notebooks/climate.ipynb",
        [
            {
                "cell_type": "markdown",
                "source": ["# Glaciology Notes\n", "Permafrost core measurements from Svalbard."],
            },
            {
                "cell_type": "code",
                "source": ["def estimate_meltwater_flux(temp):\n", "    return temp * 1.8\n"],
                "outputs": [],
            },
        ],
    )
    assert indexer.run().added == 1
    searcher = Searcher(db, embedder)
    md_hits = searcher.search("permafrost svalbard")
    code_hits = searcher.search("estimate_meltwater_flux")
    assert md_hits and md_hits[0].path.endswith("climate.ipynb")
    assert code_hits and code_hits[0].path.endswith("climate.ipynb")


def test_eml_keeps_headers_body_and_attachment_names(tmp_path):
    p = eml(
        tmp_path / "invoice.eml",
        subject="Invoice 4471 for the greenhouse",
        body="Please pay the attached invoice before the harvest.",
        attachments=("invoice-4471.pdf",),
    )
    out = extract(p, IX)
    assert out.kind == "document"
    assert "Please pay the attached invoice" in full_text(out)
    meta = "\n".join(s.text for s in out.segments if s.source == "metadata")
    assert "Subject: Invoice 4471 for the greenhouse" in meta
    assert "From: Marta Ruiz <marta@example.org>" in meta
    assert "To: Sam <sam@example.org>" in meta
    assert "Date: 2026-12-02" in meta
    assert "Attachments: invoice-4471.pdf" in meta
    assert all(s.page is None for s in out.segments)
    assert out.details and "subject: Invoice 4471" in out.details


def test_eml_html_only_message_is_read_as_text(tmp_path):
    p = tmp_path / "newsletter.eml"
    p.write_bytes(
        b"Subject: Seed catalogue\nFrom: shop@example.org\nContent-Type: text/html\n\n"
        b"<html><style>p{color:red}</style><body><p>Heirloom tomato seeds</p>"
        b'<img src="http://tracker.example/pixel.gif"></body></html>'
    )
    text = full_text(extract(p, IX))
    assert "Heirloom tomato seeds" in text
    assert "tracker.example" not in text and "color:red" not in text


def test_a_long_mailbox_is_read_until_the_indexer_has_its_chunks(tmp_path):
    # Each message is just under one chunk, so a character budget of
    # max_chunks_per_file * (chunk_chars - chunk_overlap) would stop after 6 messages
    # while the indexer still has room for 10 chunks.
    p = mbox(
        tmp_path / "long.mbox",
        [{"subject": f"s{n}", "body": "word " * 90} for n in range(40)],
    )
    cfg = IndexConfig(max_chunks_per_file=10, chunk_chars=600, chunk_overlap=300)
    out = extract(p, cfg)
    assert [s.page for s in out.segments if s.source == "text"] == list(range(1, 11))
    assert out.details == "messages: 10+"


def test_a_mailbox_read_to_the_end_is_not_marked_as_cut(tmp_path):
    p = mbox(tmp_path / "short.mbox", [{"subject": f"s{n}", "body": "hi"} for n in range(3)])
    assert extract(p, IX).details == "messages: 3"


def test_whitespace_in_a_message_does_not_use_up_the_mailbox_budget(tmp_path):
    padded = "intro" + "\n" + " " * 4000 + "\n" * 4000 + "outro"
    p = mbox(
        tmp_path / "padded.mbox",
        [{"subject": "padded", "body": padded}]
        + [{"subject": f"s{n}", "body": f"short message {n}"} for n in range(5)],
    )
    cfg = IndexConfig(max_chunks_per_file=10, chunk_chars=600, chunk_overlap=100)
    pages = [s.page for s in extract(p, cfg).segments if s.source == "text"]
    # The first message holds under 100 characters of text once cleaned, so it is one chunk
    # and the five short messages after it fit in the indexer's ten.
    assert pages == [1, 2, 3, 4, 5, 6]


def test_mbox_has_one_section_per_message(tmp_path):
    p = mbox(
        tmp_path / "inbox.mbox",
        [
            {"subject": "Ferry tickets", "body": "The ferry to Oran leaves at nine."},
            {"subject": "Boiler service", "body": "The engineer visits on Thursday."},
            {"subject": "Book club", "body": "From now on we meet in the library."},
        ],
    )
    out = extract(p, IX)
    pages = {s.page: s.text for s in out.segments if s.source == "text"}
    assert set(pages) == {1, 2, 3}
    # Each message keeps its own headers and body together, under its own page.
    assert "Subject: Ferry tickets" in pages[1] and "ferry to Oran" in pages[1]
    assert "Subject: Boiler service" in pages[2] and "engineer visits" in pages[2]
    # A body line that starts with "From " is escaped in the file and restored here.
    assert "\nFrom now on we meet" in pages[3]
    # One file-level metadata segment, so the per-file chunk limit covers the mailbox.
    assert [s.text for s in out.segments if s.source == "metadata"] == ["messages: 3"]
    assert out.details == "messages: 3"


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("noise.eml", bytes(range(256)) * 4, "no headers"),
        ("notes.eml", b"just a few words, no headers at all\n", "no headers"),
        ("plain.mbox", b"Subject: not an mbox\n\nbody\n", "'From ' line"),
        ("empty.mbox", b"From nobody Tue Dec  2 09:30:00 2026\nnot a message\n", "no e-mail"),
    ],
)
def test_corrupt_email_is_an_error_not_a_crash(tmp_path, name, data, message):
    p = tmp_path / name
    p.write_bytes(data)
    with pytest.raises(ExtractionError, match=message):
        extract(p, IX)


def test_email_found_by_subject_and_by_body_word(home, indexer, db, embedder):
    from filesonar.search import Searcher

    eml(
        home / "mail/boiler.eml",
        subject="Quarterly boiler inspection",
        body="The technician found a worn pressure valve in the cellar.",
    )
    mbox(
        home / "mail/archive.mbox",
        [
            {"subject": "Ferry tickets", "body": "The ferry to Oran leaves at nine."},
            {"subject": "Orchard pruning", "body": "Prune the quince trees before frost."},
            {"subject": "Library card", "body": "Your card renews in March."},
        ],
    )
    assert indexer.run().added == 2
    searcher = Searcher(db, embedder)
    by_subject = searcher.search("quarterly boiler inspection")
    by_body = searcher.search("worn pressure valve")
    assert by_subject and by_subject[0].path.endswith("boiler.eml")
    assert by_body and by_body[0].path.endswith("boiler.eml")
    quince = searcher.search("prune the quince trees")
    assert quince and quince[0].path.endswith("archive.mbox")
    assert quince[0].page == 2


def test_heic_caption_and_exif(tmp_path, monkeypatch):
    p = photo(tmp_path / "phone.heic", {ExifTags.Base.DateTime: "2024:05:06 12:34:56"})
    import pillow_heif

    registrations = []
    register = pillow_heif.register_heif_opener

    def record_registration():
        registrations.append(True)
        register()

    monkeypatch.setattr(pillow_heif, "register_heif_opener", record_registration)
    cap = FakeCaptioner("a phone photo")
    assert kind_for(p) == "image"
    out = extract(p, IndexConfig(ocr=False), cap)
    assert registrations == [True]
    assert out.captioned and cap.calls == 1
    assert "a phone photo" in full_text(out)
    assert "2024-05-06" in out.details


def test_heic_missing_decoder_is_skipped(home, indexer, db, monkeypatch, caplog):
    import sys

    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    paths = [home / "one.HEIC", home / "two.heif"]
    for path in paths:
        path.touch()
    assert indexer.run().failed == 0
    assert indexer.update_paths(paths).failed == 0
    assert db.all_paths() == []
    hint = (
        "HEIC files skipped; run: pipx inject filesonar pillow-heif, then run filesonar again "
        "(restart filesonar watch if it is running)"
    )
    assert caplog.messages.count(hint) == 1


def test_corrupt_heic_is_unreadable(tmp_path):
    pytest.importorskip("pillow_heif")
    p = photo(tmp_path / "broken.heic")
    data = p.read_bytes()
    # Keep only the ftyp box: the HEIF plugin claims the file, then cannot decode it.
    # (A half-cut file still decodes, since extract loads truncated images on purpose.)
    p.write_bytes(data[: int.from_bytes(data[:4], "big")])
    with pytest.raises(ExtractionError, match="unreadable image"):
        extract(p, IX)


def test_rtf_extracts_accents_and_skips_control_groups(tmp_path):
    p = rtf(
        tmp_path / "memo.rtf",
        ["Résumé for café renovation", "Budget approved — 4,500 €"],
    )
    out = extract(p, IX)
    text = full_text(out)
    assert out.kind == "document"
    assert "Résumé for café renovation" in text
    assert "café" in text
    assert "Helvetica" not in text
    assert "filesonar-test" not in text
