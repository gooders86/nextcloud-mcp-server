"""Unit tests for the mail access policy's pure logic (utils/mail_policy.py)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nextcloud_mcp_server.config import Settings
from nextcloud_mcp_server.utils.mail_policy import (
    MAIL_OPERATIONS,
    REDACTED,
    MailPolicy,
    MailPolicyError,
    mailbox_has_role,
    parse_mailbox_permissions,
    parse_redact_fields,
    redact_signature,
)

pytestmark = pytest.mark.unit

ACCOUNT = {"id": 3, "emailAddress": "Stefan@Example.org", "draftsMailboxId": 42}
INBOX = {"databaseId": 1, "name": "INBOX", "specialUse": []}
DRAFTS = {"databaseId": 42, "name": "Entwürfe", "specialUse": []}
SENT = {"databaseId": 7, "name": "Sent", "specialUse": ["\\Sent"]}
PROJECT = {"databaseId": 9, "name": "INBOX/Projekt", "specialUse": []}


def _policy(**kwargs) -> MailPolicy:
    raw = {
        "allowed_accounts": "",
        "mailbox_permissions": "",
        "subject_scope": "",
        "redact_fields": "",
    }
    raw.update(kwargs)
    return MailPolicy.from_settings(**raw)


# --- MAIL_MAILBOX_PERMISSIONS -------------------------------------------------


def test_unset_permissions_restrict_nothing():
    assert parse_mailbox_permissions("") is None
    assert parse_mailbox_permissions("   ") is None
    policy = _policy()
    assert not policy.active
    assert policy.mailbox_operations(INBOX, ACCOUNT) == frozenset(MAIL_OPERATIONS)


def test_rules_parse_roles_names_and_wildcards():
    rules = parse_mailbox_permissions(
        "drafts=list,delete; name:INBOX/Projekt=read; *=list"
    )
    assert rules is not None
    assert [(r.kind, r.value) for r in rules] == [
        ("role", "drafts"),
        ("name", "INBOX/Projekt"),
        ("any", ""),
    ]
    assert rules[0].operations == {"list", "delete"}


def test_a_mailbox_gets_the_union_of_matching_rules():
    policy = _policy(mailbox_permissions="drafts=delete; *=list")
    assert policy.mailbox_operations(DRAFTS, ACCOUNT) == {"list", "delete"}
    assert policy.mailbox_operations(INBOX, ACCOUNT) == {"list"}


def test_a_mailbox_no_rule_matches_gets_nothing():
    policy = _policy(mailbox_permissions="drafts=list,delete")
    assert policy.mailbox_operations(INBOX, ACCOUNT) == frozenset()
    assert policy.mailbox_operations(SENT, ACCOUNT) == frozenset()


def test_star_grants_every_operation():
    policy = _policy(mailbox_permissions="inbox=*")
    assert policy.mailbox_operations(INBOX, ACCOUNT) == frozenset(MAIL_OPERATIONS)


def test_role_prefix_and_case_are_accepted():
    rules = parse_mailbox_permissions("ROLE:Sent=LIST")
    assert rules is not None
    assert (rules[0].kind, rules[0].value, rules[0].operations) == (
        "role",
        "sent",
        {"list"},
    )


def test_name_selector_is_exact_and_may_contain_equals():
    policy = _policy(mailbox_permissions="name:a=b=read")
    assert policy.mailbox_operations({"databaseId": 5, "name": "a=b"}, ACCOUNT) == {
        "read"
    }
    assert policy.mailbox_operations({"databaseId": 6, "name": "A=B"}, ACCOUNT) == (
        frozenset()
    )


@pytest.mark.parametrize(
    "raw",
    [
        "drafts",  # no =
        "=list",  # no mailbox
        "outbox=list",  # unknown role
        "drafts=send",  # unknown operation
        "drafts=",  # grants nothing
        "name:=list",  # empty name
        ";;",  # no rule
    ],
)
def test_malformed_rules_are_rejected(raw):
    with pytest.raises(MailPolicyError):
        parse_mailbox_permissions(raw)


def test_a_malformed_policy_fails_settings_at_startup():
    with pytest.raises(ValueError, match="MAIL_MAILBOX_PERMISSIONS"):
        Settings(mail_mailbox_permissions="drafts=send")
    with pytest.raises(ValueError, match="MAIL_REDACT_FIELDS"):
        Settings(mail_redact_fields="body")


# --- roles ----------------------------------------------------------------------


def test_role_matches_special_use_with_or_without_backslash():
    assert mailbox_has_role(SENT, ACCOUNT, "sent")
    assert mailbox_has_role({"databaseId": 8, "specialUse": ["trash"]}, {}, "trash")
    assert mailbox_has_role({"databaseId": 8, "specialUse": "\\Junk"}, {}, "junk")


def test_role_matches_the_accounts_default_folder():
    # Entwürfe carries no special-use flag; the account names it the drafts box.
    assert mailbox_has_role(DRAFTS, ACCOUNT, "drafts")
    assert not mailbox_has_role(DRAFTS, {"draftsMailboxId": 99}, "drafts")


def test_inbox_matches_by_its_reserved_name():
    assert mailbox_has_role(INBOX, ACCOUNT, "inbox")
    assert mailbox_has_role({"databaseId": 2, "name": "inbox"}, {}, "inbox")
    assert not mailbox_has_role(PROJECT, ACCOUNT, "inbox")


# --- MAIL_ALLOWED_ACCOUNTS ------------------------------------------------------


def test_accounts_match_by_id_or_address_case_insensitively():
    by_id = _policy(allowed_accounts="3")
    by_mail = _policy(allowed_accounts="stefan@example.ORG")
    other = _policy(allowed_accounts="4, someone@example.org")
    assert by_id.account_allowed(ACCOUNT)
    assert by_mail.account_allowed(ACCOUNT)
    assert not other.account_allowed(ACCOUNT)
    assert _policy().account_allowed(ACCOUNT)


# --- MAIL_SUBJECT_SCOPE ---------------------------------------------------------


def test_subject_scope_is_a_case_insensitive_substring_match():
    policy = _policy(subject_scope="Berufsschule, Ticket #")
    assert policy.subject_in_scope("Nachtrag – berufsschule Do 10.12.")
    assert policy.subject_in_scope("Re: TICKET #123")
    assert not policy.subject_in_scope("Urlaubsantrag")
    assert not policy.subject_in_scope(None)
    assert _policy().subject_in_scope(None)


@given(subject=st.text(), scope=st.text(min_size=1).filter(lambda s: "," not in s))
def test_a_subject_containing_the_scope_is_always_in_scope(subject, scope):
    policy = _policy(subject_scope=scope)
    if not policy.subject_scope:  # whitespace-only scope parses to nothing
        return
    assert policy.subject_in_scope(subject + policy.subject_scope[0] + subject)


def test_list_filter_adds_a_subject_term_only_when_exact():
    single = _policy(subject_scope="Berufsschule")
    assert single.list_search_filter(None) == "subject:Berufsschule"
    assert single.list_search_filter("is:unread") == "is:unread subject:Berufsschule"
    # match:anyof would OR the added term with the caller's: leave it alone.
    assert single.list_search_filter("match:anyof from:a") == "match:anyof from:a"
    # Mail's filter splits on whitespace; several values cannot be ANDed.
    assert _policy(subject_scope="Ticket #").list_search_filter(None) is None
    assert _policy(subject_scope="a, b").list_search_filter("x") == "x"
    assert _policy().list_search_filter("x") == "x"


# --- MAIL_REDACT_FIELDS ---------------------------------------------------------


def test_unknown_redact_field_is_rejected():
    assert parse_redact_fields("To, CC") == {"to", "cc"}
    with pytest.raises(MailPolicyError):
        parse_redact_fields("to, subject")


def test_redaction_keeps_list_lengths_and_does_not_mutate():
    envelope = {
        "subject": "Hello",
        "from": [{"label": "Me", "email": "me@example.org"}],
        "to": [{"email": "boss@example.org"}, {"email": "hr@example.org"}],
        "cc": [],
        "previewText": "secret body",
    }
    policy = _policy(redact_fields="to,cc,preview")
    out = policy.redact(envelope)
    assert out["to"] == [{"label": REDACTED, "email": REDACTED}] * 2
    assert out["cc"] == []
    assert out["previewText"] == REDACTED
    assert out["from"] == envelope["from"]
    assert out["subject"] == "Hello"
    assert envelope["to"][0]["email"] == "boss@example.org"
    assert policy.hides_headers
    assert not _policy(redact_fields="preview").hides_headers


@given(
    addresses=st.lists(
        st.fixed_dictionaries({"label": st.text(), "email": st.emails()}),
        max_size=5,
    )
)
def test_no_address_survives_redaction(addresses):
    policy = _policy(redact_fields="from,to,cc,bcc")
    message = {key: list(addresses) for key in ("from", "to", "cc", "bcc")}
    out = policy.redact(message)
    for key in ("from", "to", "cc", "bcc"):
        assert len(out[key]) == len(addresses)
        assert all(
            entry == {"label": REDACTED, "email": REDACTED} for entry in out[key]
        )


def test_restricts_access_vs_active():
    assert _policy(redact_fields="to").active
    assert not _policy(redact_fields="to").restricts_access
    assert _policy(subject_scope="x").restricts_access
    assert _policy(allowed_accounts="1").restricts_access
    assert _policy(mailbox_permissions="*=list").restricts_access


def test_filter_terms_on_redacted_fields_are_reported():
    policy = _policy(redact_fields="to,bcc")
    assert policy.redacted_filter_terms("is:unread TO:boss@x subject:a") == ["to:"]
    assert policy.redacted_filter_terms("bcc:a from:b") == ["bcc:"]
    assert policy.redacted_filter_terms("mentions:true") == ["mentions:"]
    assert policy.redacted_filter_terms("from:me@x subject:to:x") == []
    assert policy.redacted_filter_terms(None) == []
    assert _policy(redact_fields="from").redacted_filter_terms("mentions:true") == []
    assert _policy(redact_fields="preview").redacted_filter_terms("to:a") == []


@pytest.mark.parametrize(
    ("env", "field", "expected"),
    [
        ({"MAIL_ALLOWED_ACCOUNTS": "1"}, "mail_allowed_accounts", "1"),
        ({"MAIL_ALLOWED_ACCOUNTS": "1, 2"}, "mail_allowed_accounts", "1, 2"),
        ({"MAIL_SUBJECT_SCOPE": "2026"}, "mail_subject_scope", "2026"),
        ({"MAIL_SUBJECT_SCOPE": "1.10"}, "mail_subject_scope", "1.10"),
        ({"MAIL_SUBJECT_SCOPE": "true"}, "mail_subject_scope", "true"),
        (
            {"MAIL_MAILBOX_PERMISSIONS": "drafts=list"},
            "mail_mailbox_permissions",
            "drafts=list",
        ),
        ({"MAIL_REDACT_FIELDS": "to,cc,bcc"}, "mail_redact_fields", "to,cc,bcc"),
    ],
)
def test_policy_settings_from_env_stay_text(monkeypatch, env, field, expected):
    """Dynaconf types env values (``1`` -> int); the policy needs the text."""
    from nextcloud_mcp_server.config import _build_settings, _reload_config

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    _reload_config()
    _build_settings.cache_clear()
    try:
        settings = _build_settings()
        assert getattr(settings, field) == expected
        assert settings.mail_policy.active
    finally:
        for key in env:
            monkeypatch.delenv(key)
        _reload_config()
        _build_settings.cache_clear()


def test_single_account_id_from_env_is_allowed(monkeypatch):
    from nextcloud_mcp_server.config import _build_settings, _reload_config

    monkeypatch.setenv("MAIL_ALLOWED_ACCOUNTS", "1")
    _reload_config()
    _build_settings.cache_clear()
    try:
        policy = _build_settings().mail_policy
        assert policy.account_allowed({"id": 1, "emailAddress": "a@example.org"})
        assert not policy.account_allowed({"id": 2, "emailAddress": "b@example.org"})
    finally:
        monkeypatch.delenv("MAIL_ALLOWED_ACCOUNTS")
        _reload_config()
        _build_settings.cache_clear()


# --- signature --------------------------------------------------------------

SECRETS = ("Jane Doe", "jane@example.org", "0123 456")
SIGNATURE = (
    '<p style="margin:0;">Regards,</p><p>Jane Doe | '
    '<a href="mailto:jane@example.org">jane@example.org</a> | 0123 456</p>'
)


@pytest.mark.parametrize(
    "body",
    [
        f'<p>Grüße: 3 &lt; 4</p><br /><div class="signature">{SIGNATURE}</div>\n',
        f'<p>Grüße: 3 &lt; 4</p><div class="signature"><div>{SIGNATURE}</div></div>',
        f"<p>Grüße: 3 &lt; 4</p><div class='x Signature'>{SIGNATURE}",
        f'<p>Grüße: 3 &lt; 4</p><div class="moz-signature">{SIGNATURE}</div>',
        "Grüße: 3 &lt; 4\n\n-- \nJane Doe\njane@example.org\n0123 456",
        "Grüße: 3 &lt; 4\r\n\r\n--\r\nJane Doe\r\njane@example.org | 0123 456",
    ],
)
def test_redacting_from_masks_the_signature(body):
    out = _policy(redact_fields="from").redact({"body": body})["body"]
    assert "Grüße: 3 &lt; 4" in out
    assert REDACTED in out
    assert not [secret for secret in SECRETS if secret in out]


def test_text_after_the_signature_is_kept():
    out = redact_signature(f'<div class="signature">{SIGNATURE}</div><p>quoted</p>')
    assert out == f"<div>{REDACTED}</div><p>quoted</p>"


@pytest.mark.parametrize(
    "body",
    ["", "<p>Your signature is missing</p>", "a -- b", "| a |\n|---|\n--- x"],
)
def test_a_body_without_a_signature_is_unchanged(body):
    assert redact_signature(body) == body


def test_the_signature_stays_unless_from_is_redacted():
    body = f'<div class="signature">{SIGNATURE}</div>'
    assert _policy(redact_fields="to").redact({"body": body})["body"] == body
