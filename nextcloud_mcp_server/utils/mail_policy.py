"""Mail access policy: parsing, matching and redaction (no I/O).

Four independent operator settings narrow what the Mail tools, and mail
indexing for semantic search, can reach. Each is off when empty; with none set
the Mail tools behave exactly as before.

``MAIL_ALLOWED_ACCOUNTS``
    Comma-separated mail account ids or email addresses. Other accounts are
    hidden and refused.

``MAIL_MAILBOX_PERMISSIONS``
    ``<mailbox>=<op>,<op>; <mailbox>=<op>; ...``. A mailbox is a role
    (``inbox``, ``drafts``, ``sent``, ``trash``, ``junk``, ``archive``), an exact
    IMAP name as ``name:<name>``, or ``*`` for every mailbox. An operation is
    ``list``, ``read``, ``flag``, ``tag``, ``move``, ``delete`` or ``*``. A
    mailbox gets the union of every rule that matches it; a mailbox no rule
    matches gets nothing.

``MAIL_SUBJECT_SCOPE``
    Comma-separated substrings (case-insensitive). Only messages whose subject
    contains one of them are reachable.

``MAIL_REDACT_FIELDS``
    Comma-separated envelope fields (``from``, ``to``, ``cc``, ``bcc``,
    ``preview``) replaced by ``[redacted]`` in every answer. An address list
    keeps its length, so "is a recipient set?" stays answerable. ``from`` also
    masks the signature in a message body, which names the sender again.

This module holds only the pure logic, so ``config.py`` can validate the
settings at startup without importing the server. Enforcement against the Mail
API lives in ``nextcloud_mcp_server.server.mail_access``.

Threat model: like ``EXCLUDED_TAGS``/``ALLOWED_TAGS``, this limits what an LLM
can reach through this server's tools. It does not limit the Nextcloud account
whose credentials the server uses.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import lxml.html  # type: ignore[import-untyped]
from lxml.etree import LxmlError  # type: ignore[import-untyped]  # ty: ignore[import-not-found]

from nextcloud_mcp_server.utils.parsing import split_csv

#: Operations a mailbox rule can grant.
MAIL_OPERATIONS: tuple[str, ...] = ("list", "read", "flag", "tag", "move", "delete")

#: Mailbox roles, matched against Mail's special-use flags and the account's
#: configured default folders. ``inbox`` also matches a mailbox named INBOX.
MAILBOX_ROLES: tuple[str, ...] = ("inbox", "drafts", "sent", "trash", "junk", "archive")

#: Envelope fields MAIL_REDACT_FIELDS can mask.
REDACTABLE_FIELDS: tuple[str, ...] = ("from", "to", "cc", "bcc", "preview")

#: Placeholder written over a redacted value.
REDACTED = "[redacted]"

# Account keys holding the mailbox a user picked as the default for a role
# (Mail's account settings, "Default folders").
_ROLE_ACCOUNT_KEYS: dict[str, str] = {
    "drafts": "draftsMailboxId",
    "sent": "sentMailboxId",
    "trash": "trashMailboxId",
    "junk": "junkMailboxId",
    "archive": "archiveMailboxId",
}

_ADDRESS_FIELDS: tuple[str, ...] = ("from", "to", "cc", "bcc")


class MailPolicyError(ValueError):
    """A mail access policy setting that cannot be parsed."""


@dataclass(frozen=True)
class MailboxRule:
    """One ``<mailbox>=<ops>`` rule of ``MAIL_MAILBOX_PERMISSIONS``.

    ``kind`` is ``"role"``, ``"name"`` or ``"any"``; ``value`` is the role or
    the exact IMAP name (empty for ``any``).
    """

    kind: str
    value: str
    operations: frozenset[str]

    def matches(self, mailbox: Mapping[str, Any], account: Mapping[str, Any]) -> bool:
        """Whether this rule applies to *mailbox* of *account*."""
        if self.kind == "any":
            return True
        if self.kind == "name":
            return mailbox.get("name") == self.value
        return mailbox_has_role(mailbox, account, self.value)


def mailbox_has_role(
    mailbox: Mapping[str, Any], account: Mapping[str, Any], role: str
) -> bool:
    """Whether *mailbox* plays *role* for *account*.

    True when Mail flags the mailbox with that special use, when the account's
    default folder for the role is this mailbox, or, for ``inbox``, when the
    mailbox is named INBOX (IMAP's reserved name; INBOX carries no flag).
    """
    special = mailbox.get("specialUse") or []
    if isinstance(special, str):
        special = [special]
    flags = {str(s).lstrip("\\").lower() for s in special}
    if role in flags:
        return True
    key = _ROLE_ACCOUNT_KEYS.get(role)
    mailbox_id = mailbox.get("databaseId")
    if key and mailbox_id is not None and account.get(key) == mailbox_id:
        return True
    return role == "inbox" and str(mailbox.get("name", "")).upper() == "INBOX"


def parse_mailbox_permissions(raw: str | None) -> tuple[MailboxRule, ...] | None:
    """Parse ``MAIL_MAILBOX_PERMISSIONS``; ``None`` when unset (no restriction).

    Raises:
        MailPolicyError: for a malformed rule, an unknown role or operation.
    """
    text = (raw or "").strip()
    if not text:
        return None
    rules: list[MailboxRule] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        selector, sep, ops_text = chunk.rpartition("=")
        selector = selector.strip()
        if not sep or not selector:
            raise MailPolicyError(
                f"MAIL_MAILBOX_PERMISSIONS: {chunk!r} is not <mailbox>=<operations>"
            )
        rules.append(
            MailboxRule(*_parse_selector(selector), _parse_operations(ops_text, chunk))
        )
    if not rules:
        raise MailPolicyError("MAIL_MAILBOX_PERMISSIONS holds no rule")
    return tuple(rules)


def _parse_selector(selector: str) -> tuple[str, str]:
    if selector == "*":
        return "any", ""
    if selector.lower().startswith("name:"):
        name = selector[5:].strip()
        if not name:
            raise MailPolicyError("MAIL_MAILBOX_PERMISSIONS: empty name: selector")
        return "name", name
    role = selector.lower()
    if role.startswith("role:"):
        role = role[5:].strip()
    if role not in MAILBOX_ROLES:
        raise MailPolicyError(
            f"MAIL_MAILBOX_PERMISSIONS: unknown mailbox {selector!r}; use a role "
            f"({', '.join(MAILBOX_ROLES)}), name:<IMAP name> or *"
        )
    return "role", role


def _parse_operations(ops_text: str, chunk: str) -> frozenset[str]:
    ops: set[str] = set()
    for op in split_csv(ops_text):
        op = op.lower()
        if op == "*":
            ops.update(MAIL_OPERATIONS)
        elif op in MAIL_OPERATIONS:
            ops.add(op)
        else:
            raise MailPolicyError(
                f"MAIL_MAILBOX_PERMISSIONS: unknown operation {op!r} in {chunk!r}; "
                f"use {', '.join(MAIL_OPERATIONS)} or *"
            )
    if not ops:
        raise MailPolicyError(f"MAIL_MAILBOX_PERMISSIONS: {chunk!r} grants nothing")
    return frozenset(ops)


def parse_redact_fields(raw: str | None) -> frozenset[str]:
    """Parse ``MAIL_REDACT_FIELDS``.

    Raises:
        MailPolicyError: for an unknown field name.
    """
    names = {name.lower() for name in split_csv(raw or "")}
    unknown = names - set(REDACTABLE_FIELDS)
    if unknown:
        raise MailPolicyError(
            f"MAIL_REDACT_FIELDS: unknown field(s) {', '.join(sorted(unknown))}; "
            f"use {', '.join(REDACTABLE_FIELDS)}"
        )
    return frozenset(names)


@dataclass(frozen=True)
class MailPolicy:
    """The parsed mail access policy. The default instance restricts nothing."""

    allowed_accounts: frozenset[str] = frozenset()
    mailbox_rules: tuple[MailboxRule, ...] | None = None
    subject_scope: tuple[str, ...] = ()
    redact_fields: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_settings(
        cls,
        allowed_accounts: str | None,
        mailbox_permissions: str | None,
        subject_scope: str | None,
        redact_fields: str | None,
    ) -> MailPolicy:
        """Build a policy from the four raw setting values.

        Raises:
            MailPolicyError: when a value cannot be parsed.
        """
        return cls(
            allowed_accounts=frozenset(
                a.lower() for a in split_csv(allowed_accounts or "")
            ),
            mailbox_rules=parse_mailbox_permissions(mailbox_permissions),
            subject_scope=tuple(s for s in split_csv(subject_scope or "") if s.strip()),
            redact_fields=parse_redact_fields(redact_fields),
        )

    # --- what is restricted -------------------------------------------------

    @property
    def restricts_access(self) -> bool:
        """Whether any account, mailbox or subject restriction is set."""
        return bool(
            self.allowed_accounts
            or self.mailbox_rules is not None
            or self.subject_scope
        )

    @property
    def active(self) -> bool:
        """Whether the policy changes anything at all."""
        return self.restricts_access or bool(self.redact_fields)

    @property
    def hides_headers(self) -> bool:
        """Whether an address field is redacted (so raw sources must be refused)."""
        return bool(self.redact_fields & set(_ADDRESS_FIELDS))

    # --- matching -----------------------------------------------------------

    def account_allowed(self, account: Mapping[str, Any]) -> bool:
        """Whether *account* (a Mail account dict) is in MAIL_ALLOWED_ACCOUNTS."""
        if not self.allowed_accounts:
            return True
        keys = {str(account.get("id", "")).lower()}
        for email_key in ("emailAddress", "email"):
            email = account.get(email_key)
            if isinstance(email, str) and email:
                keys.add(email.lower())
        return bool(keys & self.allowed_accounts)

    def mailbox_operations(
        self, mailbox: Mapping[str, Any], account: Mapping[str, Any]
    ) -> frozenset[str]:
        """Operations allowed in *mailbox* of an allowed *account*."""
        if self.mailbox_rules is None:
            return frozenset(MAIL_OPERATIONS)
        ops: set[str] = set()
        for rule in self.mailbox_rules:
            if rule.matches(mailbox, account):
                ops |= rule.operations
        return frozenset(ops)

    def subject_in_scope(self, subject: object) -> bool:
        """Whether a message with *subject* is inside MAIL_SUBJECT_SCOPE."""
        if not self.subject_scope:
            return True
        text = subject.casefold() if isinstance(subject, str) else ""
        return any(part.casefold() in text for part in self.subject_scope)

    def list_search_filter(self, search_filter: str | None) -> str | None:
        """The filter to send to Mail for a listing.

        Adds a ``subject:`` term so Mail narrows the page server-side, but only
        when that is exact: a single scope value without whitespace and a
        filter that does not OR its terms (``match:anyof``). Results are always
        filtered again with :meth:`subject_in_scope`, which is authoritative.
        """
        if len(self.subject_scope) != 1:
            return search_filter
        scope = self.subject_scope[0]
        current = search_filter or ""
        if any(ch.isspace() for ch in scope) or "match:" in current.lower():
            return search_filter
        return f"{current} subject:{scope}".strip()

    def redacted_filter_terms(self, search_filter: str | None) -> list[str]:
        """Filter terms that would search a redacted field, in their order.

        Mail splits a filter on spaces and reads ``<type>:<value>`` tokens,
        with the type case-insensitive. Searching ``to:someone`` would tell a
        caller whether that address is a recipient even with ``to`` masked in
        the results, so such terms are refused. ``mentions:`` (whether the
        account's own address is among the recipients) counts as a ``to``/
        ``cc`` search.
        """
        if not search_filter or not self.hides_headers:
            return []
        hidden = {name for name in _ADDRESS_FIELDS if name in self.redact_fields}
        if hidden & {"to", "cc"}:
            hidden.add("mentions")
        terms = []
        for token in search_filter.split(" "):
            kind, sep, _ = token.partition(":")
            if sep and kind.lower() in hidden:
                terms.append(f"{kind.lower()}:")
        return terms

    # --- redaction ----------------------------------------------------------

    def redact(self, data: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of an envelope or message dict with fields masked.

        Address lists keep their length, each entry replaced by a placeholder.
        ``preview`` covers Mail's ``previewText`` and ``summary``. ``from``
        covers the signature in the body (see :func:`redact_signature`).
        """
        if not self.redact_fields:
            return dict(data)
        out = dict(data)
        for name in _ADDRESS_FIELDS:
            if name in self.redact_fields and name in out:
                out[name] = _redact_addresses(out[name])
        if "from" in self.redact_fields and isinstance(out.get("body"), str):
            out["body"] = redact_signature(out["body"])
        if "preview" in self.redact_fields:
            for key in ("previewText", "summary"):
                if out.get(key):
                    out[key] = REDACTED
        return out


def _redact_addresses(addresses: object) -> list[dict[str, str]]:
    if not isinstance(addresses, Iterable) or isinstance(addresses, (str, bytes)):
        return []
    return [{"label": REDACTED, "email": REDACTED} for _ in addresses]


# The RFC 3676 separator on a line of its own; everything below is signature.
_SIGNATURE_SEPARATOR = re.compile(r"^-- ?\r?$", re.MULTILINE)


def redact_signature(body: str) -> str:
    """Return *body* with its signature replaced by a placeholder.

    Covers the ``-- `` separator of plain text and HTML elements whose class
    names a signature: ``signature`` (Nextcloud Mail), ``moz-signature``,
    ``gmail_signature``. A signature typed as ordinary text is not recognised.
    HTML that cannot be parsed is masked whole (fail closed).
    """
    separator = _SIGNATURE_SEPARATOR.search(body)
    if separator:
        body = body[: separator.start()] + REDACTED
    if "signature" not in body.lower():
        return body
    try:
        root = lxml.html.fragment_fromstring(body, create_parent="div")
        marked = [
            element
            for element in root.iterdescendants()
            if "signature" in (element.get("class") or "").lower()
        ]
        if not marked:
            return body
        for element in marked:
            # clear() also drops the children and attributes.
            element.clear(keep_tail=True)
            element.text = REDACTED
        return (root.text or "") + "".join(
            lxml.html.tostring(child, encoding="unicode") for child in root
        )
    except (LxmlError, ValueError):
        return REDACTED
