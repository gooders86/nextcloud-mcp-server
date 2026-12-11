"""Enforce the mail access policy against the Mail API.

The settings and their pure logic (parsing, matching, redaction) live in
:mod:`nextcloud_mcp_server.utils.mail_policy`. This module resolves the policy
against a user's real accounts and mailboxes and turns a violation into an
``MCPError``.

Every check fails *closed*: when the accounts, mailboxes or a message's
envelope cannot be read, the call is refused rather than let through
unchecked. With no policy setting active none of these helpers makes a
request, so the Mail tools behave exactly as before.

A message is checked through its cached envelope
(:meth:`~nextcloud_client.mail.MailClient.get_envelope`), which gives its
mailbox and subject without an IMAP round trip.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from httpx2 import HTTPStatusError, RequestError
from mcp.shared.exceptions import MCPError
from nextcloud_client.mail import MailClient

from nextcloud_mcp_server.config import get_settings
from nextcloud_mcp_server.utils.mail_policy import MailPolicy, mailbox_has_role

logger = logging.getLogger(__name__)

_POLICY_NAMES = "MAIL_ALLOWED_ACCOUNTS / MAIL_MAILBOX_PERMISSIONS / MAIL_SUBJECT_SCOPE"


def current_policy() -> MailPolicy:
    """The configured mail access policy."""
    return get_settings().mail_policy


def access_denied(what: str) -> MCPError:
    """The error for an object outside the policy. Says nothing about its content."""
    return MCPError(
        code=-1,
        message=f"Access denied: {what} is outside the mail access policy "
        f"({_POLICY_NAMES}).",
    )


def policy_unavailable(error: Exception) -> MCPError:
    """The error when the policy cannot be checked (fail closed)."""
    return MCPError(
        code=-1,
        message="Access denied: the mail access policy could not be checked "
        f"({type(error).__name__}), so the call was refused.",
    )


@dataclass
class MailScope:
    """The policy resolved against one user's accounts and mailboxes."""

    policy: MailPolicy
    accounts: dict[int, dict[str, Any]] = field(default_factory=dict)
    mailboxes: dict[int, dict[str, Any]] = field(default_factory=dict)
    operations: dict[int, frozenset[str]] = field(default_factory=dict)

    def allows(self, mailbox_id: object, operation: str) -> bool:
        """Whether *operation* is allowed in the mailbox *mailbox_id*."""
        if not isinstance(mailbox_id, int):
            return False
        return operation in self.operations.get(mailbox_id, frozenset())

    def visible_mailboxes(
        self, mailboxes: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """The mailboxes the policy grants any operation in."""
        return [m for m in mailboxes if self.operations.get(m.get("databaseId", -1))]


def _restricts_mailboxes(policy: MailPolicy) -> bool:
    """Whether accounts or mailboxes are restricted (so the scope must be resolved)."""
    return bool(policy.allowed_accounts) or policy.mailbox_rules is not None


async def resolve_scope(mail: MailClient, policy: MailPolicy) -> MailScope:
    """Resolve *policy* against the user's accounts and their mailboxes.

    Raises whatever the Mail API raises; callers decide how to fail closed.
    """
    scope = MailScope(policy=policy)
    for account in await mail.list_accounts():
        account_id = account.get("id")
        if not isinstance(account_id, int) or not policy.account_allowed(account):
            continue
        scope.accounts[account_id] = account
        for mailbox in await mail.get_mailboxes(account_id):
            mailbox_id = mailbox.get("databaseId")
            if not isinstance(mailbox_id, int):
                continue
            scope.mailboxes[mailbox_id] = mailbox
            scope.operations[mailbox_id] = policy.mailbox_operations(mailbox, account)
    return scope


async def checked_scope(mail: MailClient, policy: MailPolicy) -> MailScope:
    """:func:`resolve_scope`, with a lookup failure turned into a refusal."""
    try:
        return await resolve_scope(mail, policy)
    except (HTTPStatusError, RequestError) as e:
        logger.warning("Mail access policy lookup failed: %s", e, exc_info=True)
        raise policy_unavailable(e) from e


async def require_account(mail: MailClient, account_id: int) -> None:
    """Refuse *account_id* unless MAIL_ALLOWED_ACCOUNTS permits it."""
    policy = current_policy()
    if not policy.allowed_accounts:
        return
    try:
        accounts = await mail.list_accounts()
    except (HTTPStatusError, RequestError) as e:
        logger.warning("Mail account lookup for the policy failed: %s", e)
        raise policy_unavailable(e) from e
    for account in accounts:
        if account.get("id") == account_id and policy.account_allowed(account):
            return
    raise access_denied(f"mail account {account_id}")


async def require_mailbox(
    mail: MailClient, mailbox_id: int, operation: str
) -> MailScope | None:
    """Refuse *operation* in *mailbox_id* unless the policy grants it.

    Returns the resolved scope, or ``None`` when no account/mailbox rule is set.
    """
    policy = current_policy()
    if not _restricts_mailboxes(policy):
        return None
    scope = await checked_scope(mail, policy)
    if not scope.allows(mailbox_id, operation):
        raise access_denied(f"mailbox {mailbox_id} ({operation})")
    return scope


async def fetch_envelope(mail: MailClient, message_id: int) -> dict[str, Any]:
    """The cached envelope of *message_id* (its mailbox and subject).

    Mail answers 403 for an id it cannot find for this user and 404 for a
    missing route target; both read as *not found*. Any other failure means
    the check cannot be made, so the call is refused.
    """
    try:
        envelope = await mail.get_envelope(message_id)
    except HTTPStatusError as e:
        if e.response.status_code in (403, 404):
            raise MCPError(code=-1, message=f"Message {message_id} not found") from e
        logger.warning("Envelope lookup for the mail policy failed: %s", e)
        raise policy_unavailable(e) from e
    except RequestError as e:
        logger.warning("Envelope lookup for the mail policy failed: %s", e)
        raise policy_unavailable(e) from e
    if not envelope:
        raise MCPError(code=-1, message=f"Message {message_id} not found")
    return envelope


async def drafts_mailboxes(
    mail: MailClient, account_id: int | None = None
) -> dict[int, int]:
    """Drafts mailbox id -> account id, over the accounts the policy allows.

    A mailbox is a drafts mailbox by its special-use flag or because the
    account names it as its drafts folder (see ``mailbox_has_role``). With
    *account_id*, only that account (refused when the policy hides it).
    """
    policy = current_policy()
    try:
        accounts = [a for a in await mail.list_accounts() if policy.account_allowed(a)]
        if account_id is not None:
            accounts = [a for a in accounts if a.get("id") == account_id]
            if not accounts:
                raise access_denied(f"mail account {account_id}")
        found: dict[int, int] = {}
        for account in accounts:
            for mailbox in await mail.get_mailboxes(account["id"]):
                if mailbox_has_role(mailbox, account, "drafts"):
                    found[mailbox["databaseId"]] = account["id"]
    except (HTTPStatusError, RequestError) as e:
        logger.warning("Drafts mailbox lookup failed: %s", e)
        raise MCPError(
            code=-1, message=f"Could not look up the drafts mailbox: {e}"
        ) from e
    return found


async def require_draft(mail: MailClient, message_id: int) -> None:
    """Refuse unless *message_id* sits in a drafts mailbox of an allowed account."""
    envelope = await fetch_envelope(mail, message_id)
    if envelope.get("mailboxId") not in await drafts_mailboxes(mail):
        raise access_denied(f"message {message_id} is not a draft")


async def require_message(
    mail: MailClient, message_id: int, operation: str
) -> dict[str, Any] | None:
    """Refuse *operation* on *message_id* unless the policy grants it.

    Checks the message's mailbox (for *operation*) and its subject against
    MAIL_SUBJECT_SCOPE, using the cached envelope. Returns the envelope, or
    ``None`` when no restriction is configured (nothing was fetched).
    """
    policy = current_policy()
    if not policy.restricts_access:
        return None
    envelope = await fetch_envelope(mail, message_id)

    if _restricts_mailboxes(policy):
        scope = await checked_scope(mail, policy)
        if not scope.allows(envelope.get("mailboxId"), operation):
            raise access_denied(f"message {message_id} ({operation})")
    if not policy.subject_in_scope(envelope.get("subject")):
        raise access_denied(f"message {message_id}")
    return envelope


def visible_accounts(accounts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The accounts MAIL_ALLOWED_ACCOUNTS permits."""
    policy = current_policy()
    return [a for a in accounts if policy.account_allowed(a)]


def in_subject_scope(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The envelopes inside MAIL_SUBJECT_SCOPE."""
    policy = current_policy()
    return [m for m in messages if policy.subject_in_scope(m.get("subject"))]


def redact(data: dict[str, Any]) -> dict[str, Any]:
    """*data* (an envelope or message dict) with MAIL_REDACT_FIELDS masked."""
    return current_policy().redact(data)


def refuse_redacted_filter(search_filter: str | None) -> None:
    """Refuse a search filter that searches a field MAIL_REDACT_FIELDS hides."""
    terms = current_policy().redacted_filter_terms(search_filter)
    if terms:
        raise MCPError(
            code=-1,
            message="Access denied: search_filter searches fields that "
            f"MAIL_REDACT_FIELDS hides ({', '.join(dict.fromkeys(terms))}).",
        )


def require_subject(subject: str) -> None:
    """Refuse writing a message whose subject is outside MAIL_SUBJECT_SCOPE.

    Without the check, a caller limited to one subject could still write
    drafts (or send mail) about anything; it just could not read them back.
    """
    if not current_policy().subject_in_scope(subject):
        raise access_denied("this subject (MAIL_SUBJECT_SCOPE)")


def refuse_raw_source() -> None:
    """Refuse a raw RFC 2822 source while header fields are redacted."""
    if current_policy().hides_headers:
        raise MCPError(
            code=-1,
            message="Access denied: the raw message source is unavailable while "
            "MAIL_REDACT_FIELDS hides address fields (the headers would show "
            "them).",
        )
