"""Saved e-mail (``.eml`` and ``.mbox``), read with the standard library only.

An ``.eml`` file holds one message; an ``.mbox`` file holds a whole mailbox. These files
come from anywhere, so:

- nothing is fetched: HTML mail is reduced to the text a reader sees, and remote images
  and links are never followed;
- nothing is executed or saved: attachments contribute their file names only;
- sizes are bounded: a mailbox yields at most ``MAX_MESSAGES`` messages, one message
  at most ``MAX_BODY_CHARS`` characters of body text, and one header value or attachment
  name at most ``MAX_HEADER_CHARS`` characters.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from email import message_from_bytes, policy, utils
from email.message import EmailMessage

from .office import html_to_text

log = logging.getLogger(__name__)

MAX_MESSAGES = 5_000
MAX_BODY_CHARS = 500_000
MAX_ATTACHMENT_NAMES = 20
MAX_HEADER_CHARS = 1_000  # one header value or attachment name, e.g. a mass-mailing To: list

# A message with none of these headers is not an e-mail, however it was named.
_ENVELOPE_HEADERS = ("from", "to", "subject", "date", "message-id")
# Lines that start a message in an mbox file, with the "From " line itself dropped.
_MBOX_SEPARATOR = re.compile(rb"(?m)^From [^\n]*\n?")
# mbox escapes a body line that starts with "From " as ">From " (more ">" when nested).
_MBOX_ESCAPED = re.compile(rb"(?m)^>(>*From )")


class MailError(ValueError):
    pass


@dataclass
class Mail:
    subject: str | None = None
    sender: str | None = None
    recipients: str | None = None
    date: str | None = None
    body: str = ""
    attachments: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """The header fields a person would search by, one per line."""
        fields = (
            ("Subject", self.subject),
            ("From", self.sender),
            ("To", self.recipients),
            ("Date", self.date),
            ("Attachments", ", ".join(self.attachments) or None),
        )
        return "\n".join(f"{label}: {value}" for label, value in fields if value)


def _header(msg: EmailMessage, name: str) -> str | None:
    try:
        return " ".join(str(msg.get(name, "")).split())[:MAX_HEADER_CHARS] or None
    except Exception:  # a malformed header must not lose the message
        return None


def _date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        return utils.parsedate_to_datetime(raw).date().isoformat()
    except (TypeError, ValueError):
        return raw[:40]


def _body(msg: EmailMessage) -> str:
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
        if part is None:
            return ""
        try:
            text = part.get_content()
        except Exception:  # e.g. an unknown charset: keep what can be read
            text = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
        if part.get_content_type() == "text/html":
            _title, text = html_to_text(text)
        return text[:MAX_BODY_CHARS]
    except Exception:  # a body that cannot be read must not lose the message
        return ""


def _attachments(msg: EmailMessage) -> list[str]:
    names: list[str] = []
    try:
        for part in msg.iter_attachments():
            if name := part.get_filename():
                names.append(name[:MAX_HEADER_CHARS])
            if len(names) >= MAX_ATTACHMENT_NAMES:
                break
    except Exception as exc:  # damaged attachment parts: keep the names found so far
        log.debug("could not list all attachments: %s", exc)
    return names


def _parse(data: bytes) -> Mail | None:
    """One message, or None when the bytes carry no e-mail headers at all."""
    msg = message_from_bytes(data, policy=policy.default)
    if not any(_header(msg, name) for name in _ENVELOPE_HEADERS):
        return None
    to = _header(msg, "to")
    cc = _header(msg, "cc")
    return Mail(
        subject=_header(msg, "subject"),
        sender=_header(msg, "from"),
        recipients="; ".join(v for v in (to, cc) if v) or None,
        date=_date(_header(msg, "date")),
        body=_body(msg),
        attachments=_attachments(msg),
    )


def parse_eml(data: bytes) -> Mail:
    mail = _parse(data)
    if mail is None:
        raise MailError("not an e-mail message (no headers found)")
    return mail


def _mbox_pieces(data: bytes) -> Iterator[bytes]:
    """The text after each "From " line up to the next one, copied one piece at a time."""
    matches = _MBOX_SEPARATOR.finditer(data)
    current = next(matches, None)
    while current:
        following = next(matches, None)
        yield data[current.end() : following.start() if following else len(data)]
        current = following


def iter_mbox(data: bytes) -> Iterator[Mail]:
    """The messages of a mailbox, in file order, read one at a time.

    A caller that only keeps the beginning can stop early without parsing the rest.
    """
    data = data.lstrip()
    if not data.startswith(b"From "):
        raise MailError("not an mbox file (it does not start with a 'From ' line)")
    count = 0
    for chunk in _mbox_pieces(data):
        try:
            mail = _parse(_MBOX_ESCAPED.sub(rb"\1", chunk))
        except Exception as exc:  # one damaged message must not cost the whole mailbox
            log.debug("skipped an unreadable message: %s", exc)
            continue
        if mail is not None:
            yield mail
            count += 1
            if count >= MAX_MESSAGES:
                return
    if not count:
        raise MailError("no e-mail messages found in the mbox file")


def parse_mbox(data: bytes) -> list[Mail]:
    return list(iter_mbox(data))
