import pytest
from samples import email_message, mbox

from filesonar import mail


def test_a_mailbox_stops_at_the_message_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(mail, "MAX_MESSAGES", 2)
    p = mbox(tmp_path / "big.mbox", [{"subject": f"s{n}", "body": f"b{n}"} for n in range(5)])
    assert [m.subject for m in mail.parse_mbox(p.read_bytes())] == ["s0", "s1"]


def test_one_unreadable_message_does_not_cost_the_mailbox(tmp_path, monkeypatch):
    original = mail._parse

    def flaky(data):
        if b"Subject: s1" in data:
            raise IndexError("a header the parser cannot read")
        return original(data)

    monkeypatch.setattr(mail, "_parse", flaky)
    p = mbox(tmp_path / "mixed.mbox", [{"subject": f"s{n}", "body": f"b{n}"} for n in range(3)])
    assert [m.subject for m in mail.parse_mbox(p.read_bytes())] == ["s0", "s2"]


def test_a_header_the_parser_rejects_does_not_hide_the_message(monkeypatch):
    original = mail.EmailMessage.get

    def get(self, name, failobj=None):
        if name == "from":
            raise IndexError("malformed address")
        return original(self, name, failobj)

    monkeypatch.setattr(mail.EmailMessage, "get", get)
    parsed = mail.parse_eml(email_message("still here", "body text").as_bytes())
    assert parsed.subject == "still here"
    assert parsed.sender is None


def test_long_headers_and_attachment_names_are_cut_at_the_limit(monkeypatch):
    monkeypatch.setattr(mail, "MAX_HEADER_CHARS", 20)
    recipients = ", ".join(f"person{n}@example.org" for n in range(1000))
    msg = email_message("s" * 500, "body", to=recipients, attachments=("n" * 500 + ".pdf",))
    parsed = mail.parse_eml(msg.as_bytes())
    assert parsed.subject == "s" * 20
    assert parsed.recipients is not None and len(parsed.recipients) == 20
    assert parsed.attachments == ["n" * 20]
    assert len(parsed.summary()) < 200


def test_a_mailbox_is_parsed_one_message_at_a_time(tmp_path, monkeypatch):
    original = mail._parse
    parsed = []

    def counting(data):
        parsed.append(data)
        return original(data)

    monkeypatch.setattr(mail, "_parse", counting)
    p = mbox(tmp_path / "long.mbox", [{"subject": f"s{n}", "body": f"b{n}"} for n in range(50)])
    messages = mail.iter_mbox(p.read_bytes())
    assert next(messages).subject == "s0"
    assert len(parsed) == 1
    assert len(mail.parse_mbox(p.read_bytes())) == 50


def test_a_mailbox_is_split_at_its_from_lines():
    data = (
        b"From a@x Mon Jan  1 00:00:00 2024\nS: 1\n\nbody\n>From not a separator\n"
        b"From b@x Tue\nS: 2\n\nlast"
    )
    pieces = list(mail._mbox_pieces(data))
    assert pieces == [b"S: 1\n\nbody\n>From not a separator\n", b"S: 2\n\nlast"]
    assert pieces == mail._MBOX_SEPARATOR.split(data)[1:]


def test_a_long_body_is_cut_at_the_limit(monkeypatch):
    monkeypatch.setattr(mail, "MAX_BODY_CHARS", 10)
    parsed = mail.parse_eml(email_message("long", "x" * 100).as_bytes())
    assert parsed.body == "x" * 10


def test_attachment_names_are_listed_up_to_the_limit(monkeypatch):
    monkeypatch.setattr(mail, "MAX_ATTACHMENT_NAMES", 2)
    msg = email_message("files", "see attached", attachments=("a.pdf", "b.pdf", "c.pdf"))
    assert mail.parse_eml(msg.as_bytes()).attachments == ["a.pdf", "b.pdf"]


def test_an_unknown_charset_still_gives_the_message_text():
    raw = (
        b"Subject: Old mail\nFrom: a@example.org\n"
        b"Content-Type: text/plain; charset=made-up-charset\n"
        b"Content-Transfer-Encoding: 8bit\n\ncaf\xc3\xa9 au lait\n"
    )
    parsed = mail.parse_eml(raw)
    assert parsed.subject == "Old mail"
    assert "au lait" in parsed.body


def test_a_mailbox_with_windows_line_endings_is_split_into_messages():
    raw = (
        b"From a@example.org Tue Dec  2 09:30:00 2026\r\nSubject: one\r\n\r\nfirst\r\n\r\n"
        b"From b@example.org Tue Dec  2 09:31:00 2026\r\nSubject: two\r\n\r\nsecond\r\n"
    )
    assert [m.subject for m in mail.parse_mbox(raw)] == ["one", "two"]


def test_an_unparseable_date_is_kept_as_written():
    raw = b"Subject: x\nDate: sometime last week\n\nbody\n"
    assert mail.parse_eml(raw).date == "sometime last week"


@pytest.mark.parametrize("parse", [mail.parse_eml, mail.parse_mbox])
def test_empty_input_is_an_error(parse):
    with pytest.raises(mail.MailError):
        parse(b"")
