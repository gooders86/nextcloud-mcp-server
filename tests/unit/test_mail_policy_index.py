"""The mail access policy on the semantic-search side.

The scanner must not index mail the policy hides (and must sweep out mail that
left it), search results outside the policy are withheld, and redacted
addresses never reach indexed or rebuilt text.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest

from nextcloud_mcp_server.search.algorithms import SearchResult
from nextcloud_mcp_server.search.context import fetch_document_text
from nextcloud_mcp_server.search.verification import _mail_policy_withheld
from nextcloud_mcp_server.utils.mail_policy import MailPolicy
from nextcloud_mcp_server.vector import scanner as scanner_module
from nextcloud_mcp_server.vector.scanner import scan_mail_messages

pytestmark = pytest.mark.unit

ACCOUNTS = [
    {"id": 1, "emailAddress": "me@example.org", "draftsMailboxId": 42},
    {"id": 2, "emailAddress": "other@example.org"},
]
MAILBOXES = {
    1: [{"databaseId": 10, "name": "INBOX"}, {"databaseId": 42, "name": "Drafts"}],
    2: [{"databaseId": 100, "name": "INBOX"}],
}


@pytest.fixture
def use_policy(mocker):
    def install(**kwargs) -> MailPolicy:
        raw = dict.fromkeys(
            (
                "allowed_accounts",
                "mailbox_permissions",
                "subject_scope",
                "redact_fields",
            ),
            "",
        )
        raw.update(kwargs)
        policy = MailPolicy.from_settings(**raw)
        mocker.patch(
            "nextcloud_mcp_server.server.mail_access.get_settings",
            return_value=SimpleNamespace(mail_policy=policy),
        )
        return policy

    return install


@pytest.fixture(autouse=True)
def _clear_scanner_module_state():
    scanner_module._potentially_deleted.clear()
    scanner_module._mail_cap_logged.clear()
    scanner_module._empty_discovery_streak.clear()
    yield
    scanner_module._potentially_deleted.clear()
    scanner_module._mail_cap_logged.clear()
    scanner_module._empty_discovery_streak.clear()


def _mail_client() -> MagicMock:
    nc_client = MagicMock()
    nc_client.mail.list_accounts = AsyncMock(return_value=ACCOUNTS)
    nc_client.mail.get_mailboxes = AsyncMock(
        side_effect=lambda account_id: MAILBOXES[account_id]
    )

    async def list_messages(mailbox_id, *, limit, search_filter, view):
        return [
            {
                "databaseId": mailbox_id * 10 + 1,
                "subject": "Berufsschule",
                "dateInt": 1,
            },
            {"databaseId": mailbox_id * 10 + 2, "subject": "Privat", "dateInt": 2},
        ]

    nc_client.mail.list_messages = AsyncMock(side_effect=list_messages)
    return nc_client


class _CollectingStream:
    def __init__(self) -> None:
        self.tasks = []

    async def send(self, task) -> None:
        self.tasks.append(task)


async def test_scanner_indexes_only_mail_the_policy_lets_through(mocker, use_policy):
    use_policy(
        allowed_accounts="1",
        mailbox_permissions="drafts=list,read; inbox=list",
        subject_scope="berufsschule",
    )
    mocker.patch.object(scanner_module, "write_placeholder_point", new=AsyncMock())
    mocker.patch.object(scanner_module, "record_vector_sync_scan")
    nc_client = _mail_client()
    stream = _CollectingStream()

    await scan_mail_messages(
        user_id="alice",
        send_stream=stream,
        nc_client=nc_client,
        initial_sync=True,
        scan_id=1,
    )

    # Account 2 is not allowed; INBOX has no read grant; "Privat" is out of scope.
    assert [t.doc_id for t in stream.tasks] == ["421"]
    listed = [c.args[0] for c in nc_client.mail.list_messages.await_args_list]
    assert listed == [42]


async def test_scanner_sweeps_out_mail_that_left_the_policy(mocker, use_policy):
    use_policy(subject_scope="Berufsschule")
    mocker.patch.object(scanner_module, "get_qdrant_client", new=AsyncMock())
    # Both messages of mailbox 10 are indexed; "Privat" is now out of scope.
    mocker.patch.object(
        scanner_module,
        "_scroll_doc_ids",
        new=AsyncMock(return_value={"101", "102"}),
    )
    mocker.patch.object(
        scanner_module, "query_document_metadata", new=AsyncMock(return_value={})
    )
    mocker.patch.object(scanner_module, "write_placeholder_point", new=AsyncMock())
    mocker.patch.object(scanner_module, "record_vector_sync_scan")
    mocker.patch.object(
        scanner_module,
        "get_settings",
        return_value=MagicMock(vector_sync_scan_interval=1),
    )
    nc_client = _mail_client()
    nc_client.mail.list_accounts = AsyncMock(return_value=ACCOUNTS[:1])
    nc_client.mail.get_mailboxes = AsyncMock(return_value=MAILBOXES[1][:1])
    # Seed the grace period in the past, as a previous scan would have.
    scanner_module._potentially_deleted[("alice", "102", "mail_message")] = 0.0
    stream = _CollectingStream()

    await scan_mail_messages(
        user_id="alice",
        send_stream=stream,
        nc_client=nc_client,
        initial_sync=False,
        scan_id=1,
    )

    deletes = [t.doc_id for t in stream.tasks if t.operation == "delete"]
    assert deletes == ["102"]


def _result(doc_id: str, title: str, mailbox_id=42, doc_type="mail_message"):
    return SearchResult(
        id=doc_id,
        doc_type=doc_type,
        title=title,
        excerpt="...",
        score=0.9,
        metadata={"mailbox_id": mailbox_id} if mailbox_id is not None else None,
    )


async def test_search_withholds_results_outside_the_policy(use_policy):
    use_policy(mailbox_permissions="drafts=read", subject_scope="Berufsschule")
    client = SimpleNamespace(mail=_mail_client().mail)
    results = [
        _result("1", "Berufsschule Do"),  # granted
        _result("2", "Privat"),  # out of scope
        _result("3", "Berufsschule", mailbox_id=10),  # INBOX: no read
        _result("4", "Berufsschule", mailbox_id=None),  # no mailbox: unknown
        _result("5", "Privat", doc_type="note"),  # not mail
    ]
    assert await _mail_policy_withheld(client, results) == {"2", "3", "4"}


async def test_search_withholds_all_mail_when_the_policy_cannot_be_resolved(
    use_policy,
):
    use_policy(mailbox_permissions="drafts=read")
    mail = _mail_client().mail
    mail.list_accounts = AsyncMock(side_effect=httpx2.ConnectError("down"))
    results = [_result("1", "a"), _result("2", "b"), _result("3", "c", doc_type="note")]
    assert await _mail_policy_withheld(SimpleNamespace(mail=mail), results) == {
        "1",
        "2",
    }


async def test_search_without_a_policy_makes_no_request(use_policy):
    use_policy(redact_fields="to")
    mail = _mail_client().mail
    assert await _mail_policy_withheld(
        SimpleNamespace(mail=mail), [_result("1", "a")]
    ) == (set())
    mail.list_accounts.assert_not_awaited()


async def test_rebuilt_context_text_has_no_redacted_address(use_policy):
    use_policy(redact_fields="to,cc")
    mail = AsyncMock()
    mail.get_message.return_value = {
        "id": 5,
        "subject": "Hi",
        "from": [{"label": "Me", "email": "me@example.org"}],
        "to": [{"label": "Boss", "email": "boss@example.org"}],
        "cc": [{"email": "hr@example.org"}],
        "body": "Text",
    }
    text = await fetch_document_text(
        SimpleNamespace(mail=mail), "5", "mail_message", "alice"
    )
    assert text is not None
    assert "boss@example.org" not in text
    assert "Boss" not in text
    assert "hr@example.org" not in text
    assert "me@example.org" in text
