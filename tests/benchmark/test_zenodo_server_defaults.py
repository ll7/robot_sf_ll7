"""Issue #10286: Zenodo server-populated metadata defaults versus caller-bound fields.

Zenodo's legacy deposit API adds ``imprint_publisher="Zenodo"`` and a
``publication_date`` (UTC date of the metadata write) to a draft whose caller
metadata omits them. Only those exact unbound defaults are tolerated; every
bound field, every other extra, and every wrong default value still refuses.
All sessions are offline fakes; no credentials or live writes are involved.
"""

from __future__ import annotations

import hashlib
from copy import deepcopy
from datetime import date
from typing import Any

import pytest

from robot_sf.benchmark import zenodo_publisher as publisher
from tests.benchmark.test_zenodo_publisher import _draft_payload, _metadata, _Response, _Session

PUT_DAY = "2026-10-09"
CREATED_DAY = "2026-10-02"
CREATED = f"{CREATED_DAY}T08:15:00.123456+00:00"


class _Clock:
    """Deterministic UTC date source; each call returns the next queued date."""

    def __init__(self, *days: str) -> None:
        self.days = [date.fromisoformat(day) for day in days]
        self.calls = 0

    def __call__(self) -> date:
        self.calls += 1
        return self.days.pop(0) if len(self.days) > 1 else self.days[0]


def _reserved_state() -> dict[str, Any]:
    return publisher._seal_state(publisher._public_state(_draft_payload()))


def _remote(metadata: dict[str, Any], **extra_metadata: Any) -> dict[str, Any]:
    payload = _draft_payload()
    payload["created"] = CREATED
    payload["metadata"] = {
        **publisher._metadata_contract(metadata),
        "prereserve_doi": {"doi": "10.5281/zenodo.123", "recid": 123},
        **extra_metadata,
    }
    return payload


def _defaults(day: str = PUT_DAY) -> dict[str, Any]:
    return {"imprint_publisher": "Zenodo", "publication_date": day}


def _update(
    remote: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    *,
    readback: dict[str, Any] | None = None,
) -> tuple[_Session, dict[str, Any]]:
    session = _Session()
    session.gets = [_Response(_draft_payload()), _Response(readback or remote)]
    session.puts = [_Response(remote)]
    puts: list[dict[str, Any]] = []
    original_put = session.put

    def recording_put(url: str, **kwargs: Any) -> _Response:
        puts.append(deepcopy(kwargs))
        return original_put(url, **kwargs)

    setattr(session, "put", recording_put)  # noqa: B010 - instance-level spy
    state = publisher.update_draft_metadata(
        session,
        _reserved_state(),
        metadata or _metadata(),
        release_binding=None,
    )
    return session, {"state": state, "puts": puts}


@pytest.fixture(autouse=True)
def _no_release_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the metadata contract directly; manifest binding has separate coverage."""
    monkeypatch.setattr(publisher, "_normalize_release_binding", lambda binding: binding)
    monkeypatch.setattr(
        publisher, "_validate_release_binding_metadata", lambda metadata, _binding: metadata
    )
    monkeypatch.setattr(publisher, "_validate_state_binding", lambda *_a, **_k: None)


def test_update_accepts_exact_server_defaults_and_records_put_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail-before/pass-after: exact caller metadata plus Zenodo's two defaults."""
    monkeypatch.setattr(publisher, "_utc_today", _Clock(PUT_DAY), raising=False)
    metadata = _metadata()
    _, result = _update(_remote(metadata, **_defaults()))
    assert result["state"]["metadata_put_utc_dates"] == [PUT_DAY]
    # The caller payload is never rewritten to include or strip the defaults.
    assert result["puts"][0]["json"] == {"metadata": publisher._metadata_contract(metadata)}
    publisher._validate_state_for_operation(result["state"])


def test_update_accepts_publication_date_equal_to_created_utc_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(publisher, "_utc_today", _Clock(PUT_DAY), raising=False)
    remote = _remote(_metadata(), **_defaults(CREATED_DAY))
    remote["created"] = "2026-10-02T23:30:00-02:00"  # 2026-10-03 UTC: must convert to UTC.
    with pytest.raises(publisher.ZenodoPublisherError, match="unexpected fields"):
        _update(remote)
    remote["created"] = CREATED
    _, result = _update(remote)
    assert result["state"]["metadata_put_utc_dates"] == [PUT_DAY]


def test_update_records_both_dates_when_put_crosses_midnight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock("2026-10-09", "2026-10-10")
    monkeypatch.setattr(publisher, "_utc_today", clock, raising=False)
    _, result = _update(_remote(_metadata(), **_defaults("2026-10-10")))
    assert result["state"]["metadata_put_utc_dates"] == ["2026-10-09", "2026-10-10"]
    assert clock.calls == 2


@pytest.mark.parametrize(
    ("case", "mutate"),
    [
        ("wrong publisher", lambda md: md.update(imprint_publisher="Other")),
        ("publisher wrong case", lambda md: md.update(imprint_publisher="zenodo")),
        ("unrelated date", lambda md: md.update(publication_date="2020-01-01")),
        ("non-canonical date", lambda md: md.update(publication_date="2026-10-9")),
        ("datetime instead of date", lambda md: md.update(publication_date=f"{PUT_DAY}T00:00")),
        ("non-string date", lambda md: md.update(publication_date=20261009)),
        ("unknown extra", lambda md: md.update(notes="draft residue")),
        ("public-record relations", lambda md: md.update(relations={"version": []})),
        ("access_right_category", lambda md: md.update(access_right_category="success")),
        ("draft doi residue", lambda md: md.update(doi="10.5281/zenodo.123")),
        ("missing bound field", lambda md: md.pop("title")),
        ("bound field mismatch", lambda md: md.update(title="Different title")),
    ],
)
@pytest.mark.parametrize("phase", ["put", "readback"])
def test_update_refuses_everything_except_exact_defaults(
    monkeypatch: pytest.MonkeyPatch, case: str, mutate: Any, phase: str
) -> None:
    monkeypatch.setattr(publisher, "_utc_today", _Clock(PUT_DAY), raising=False)
    good = _remote(_metadata(), **_defaults())
    bad = deepcopy(good)
    mutate(bad["metadata"])
    state = _reserved_state()
    before = deepcopy(state)
    with pytest.raises(publisher.ZenodoPublisherError, match=r"metadata readback"):
        if phase == "put":
            _update(bad, readback=good)
        else:
            _update(good, readback=bad)
    assert state == before, case


@pytest.mark.parametrize("created", ["not-a-timestamp", f"{PUT_DAY}T10:00:00", "", None, 17])
def test_update_refuses_date_backed_only_by_malformed_created(
    monkeypatch: pytest.MonkeyPatch, created: Any
) -> None:
    """A naive or malformed created timestamp never authorizes a publication date."""
    monkeypatch.setattr(publisher, "_utc_today", _Clock("2026-10-12"), raising=False)
    remote = _remote(_metadata(), **_defaults(PUT_DAY))
    remote["created"] = created
    with pytest.raises(publisher.ZenodoPublisherError, match="unexpected fields"):
        _update(remote)


@pytest.mark.parametrize(
    ("bound", "remote_value", "accepted"),
    [
        ({"imprint_publisher": "Other"}, {"imprint_publisher": "Other"}, True),
        ({"imprint_publisher": "Other"}, {"imprint_publisher": "Zenodo"}, False),
        ({"publication_date": "2020-01-01"}, {"publication_date": "2020-01-01"}, True),
        ({"publication_date": "2020-01-01"}, {"publication_date": PUT_DAY}, False),
        ({"publication_date": "2020-01-01"}, {}, False),
    ],
)
def test_caller_bound_default_names_stay_strict(
    monkeypatch: pytest.MonkeyPatch,
    bound: dict[str, Any],
    remote_value: dict[str, Any],
    accepted: bool,
) -> None:
    """A default name the caller binds is compared exactly, never filtered away."""
    monkeypatch.setattr(publisher, "_utc_today", _Clock(PUT_DAY), raising=False)
    metadata = {**_metadata(), **bound}
    remote = _remote(_metadata(), **_defaults())
    remote["metadata"].update(remote_value)
    if not remote_value:
        remote["metadata"].pop(next(iter(bound)))
    if accepted:
        _, result = _update(remote, metadata)
        assert result["puts"][0]["json"]["metadata"] == publisher._metadata_contract(metadata)
    else:
        with pytest.raises(publisher.ZenodoPublisherError, match="metadata readback"):
            _update(remote, metadata)


def _uploaded_state(base: dict[str, Any], **published: Any) -> dict[str, Any]:
    state = dict(base)
    state.pop("integrity", None)
    state["files"] = [
        {"name": "bundle.tar.gz", "size": 6, "sha256": hashlib.sha256(b"bundle").hexdigest()}
    ]
    state.update(published)
    return publisher._seal_state(state)


def _with_file(remote: dict[str, Any], *, published: bool = False) -> dict[str, Any]:
    remote = deepcopy(remote)
    remote["files"] = [
        {
            "filename": "bundle.tar.gz",
            "size": 6,
            "links": {"download": "https://zenodo.org/api/records/123/files/bundle.tar.gz/content"},
        }
    ]
    if published:
        remote.update(submitted=True, state="done", doi="10.5281/zenodo.123")
    return remote


def _body(content: bytes = b"bundle") -> _Response:
    body = _Response({})
    body.content = content
    return body


def _updated_state(monkeypatch: pytest.MonkeyPatch, day: str = PUT_DAY) -> dict[str, Any]:
    monkeypatch.setattr(publisher, "_utc_today", _Clock(day), raising=False)
    _, result = _update(_remote(_metadata(), **_defaults(day)))
    return _uploaded_state(result["state"])


def test_draft_verify_accepts_defaults_but_keeps_cold_byte_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _updated_state(monkeypatch)
    # Verification on a later day must use the recorded PUT date, not today.
    monkeypatch.setattr(publisher, "_utc_today", _Clock("2026-10-20"), raising=False)
    remote = _with_file(_remote(_metadata(), **_defaults()))
    session = _Session()
    session.gets = [_Response(remote), _body()]
    report = publisher.verify(session, deepcopy(state), _metadata(), release_binding=None)
    assert report["status"] == "pass", report
    session.gets = [_Response(remote), _body(b"bundlX")]
    report = publisher.verify(session, deepcopy(state), _metadata(), release_binding=None)
    assert report["status"] == "fail"
    assert report["problems"] == ["remote file bundle.tar.gz SHA-256 does not match uploaded bytes"]


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        ({"imprint_publisher": "Other"}, "metadata.imprint_publisher"),
        ({"publication_date": "2026-10-20"}, "metadata.publication_date"),
        ({"notes": "residue"}, "metadata.notes"),
        ({"doi": "10.5281/zenodo.123"}, "metadata.doi"),
    ],
)
def test_draft_verify_refuses_wrong_defaults_and_unknown_extras(
    monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any], problem: str
) -> None:
    """Retry/resume date 2026-10-20 is never a replacement for the recorded PUT date."""
    state = _updated_state(monkeypatch)
    monkeypatch.setattr(publisher, "_utc_today", _Clock("2026-10-20"), raising=False)
    remote = _with_file(_remote(_metadata(), **{**_defaults(), **extra}))
    session = _Session()
    session.gets = [_Response(remote), _body()]
    report = publisher.verify(session, deepcopy(state), _metadata(), release_binding=None)
    assert report["status"] == "fail"
    assert any(problem in item for item in report["problems"]), report


def test_publish_fresh_verification_refuses_extra_before_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _updated_state(monkeypatch)
    remote = _with_file(_remote(_metadata(), **_defaults()))
    session = _Session()
    session.gets = [_Response(remote), _body()]
    assert publisher.verify(session, state, _metadata(), release_binding=None)["status"] == "pass"
    drifted = deepcopy(remote)
    drifted["metadata"]["notes"] = "added after verification"
    session.gets = [_Response(drifted), _body()]
    session.posts = [_Response(_with_file(remote, published=True))]
    with pytest.raises(publisher.ZenodoPublisherError, match="metadata.notes"):
        publisher.publish(session, state, _metadata(), release_binding=None)
    assert len(session.posts) == 1, "publish POST must not be sent after drift"


def test_publish_carries_put_date_and_published_verify_audits_each_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _updated_state(monkeypatch)
    draft = _with_file(_remote(_metadata(), **_defaults()))
    session = _Session()
    session.gets = [_Response(draft), _body()]
    assert publisher.verify(session, state, _metadata(), release_binding=None)["status"] == "pass"
    published = _with_file(draft, published=True)
    # The legacy serializer dumps the minted DOI into published deposition metadata.
    published["metadata"]["doi"] = "10.5281/zenodo.123"
    session.gets = [_Response(draft), _body()]
    session.posts = [_Response(published)]
    result = publisher.publish(session, state, _metadata(), release_binding=None)
    assert result["metadata_put_utc_dates"] == [PUT_DAY]
    record = {
        "id": 123,
        "conceptrecid": "122",
        "doi": "10.5281/zenodo.123",
        "status": "published",
        # Public-record-only serializer fields are never compared as caller metadata.
        "metadata": {"relations": {"version": [{"index": 0}]}, "access_right_category": "success"},
        "files": [
            {
                "key": "bundle.tar.gz",
                "size": 6,
                "links": {"self": "https://zenodo.org/api/records/123/files/bundle.tar.gz/content"},
            }
        ],
    }
    session.gets = [_Response(published), _Response(record), _body()]
    report = publisher.verify(session, deepcopy(result), _metadata(), release_binding=None)
    assert report["status"] == "pass", report

    wrong_doi = deepcopy(published)
    wrong_doi["metadata"]["doi"] = "10.5281/zenodo.999"
    session.gets = [_Response(wrong_doi), _Response(record), _body()]
    report = publisher.verify(session, deepcopy(result), _metadata(), release_binding=None)
    assert any("metadata.doi" in item for item in report["problems"]), report

    relations = deepcopy(published)
    relations["metadata"]["relations"] = {"version": []}
    session.gets = [_Response(relations), _Response(record), _body()]
    report = publisher.verify(session, deepcopy(result), _metadata(), release_binding=None)
    assert any("metadata.relations" in item for item in report["problems"]), report


@pytest.mark.parametrize("recorded", ["2026-10-09", ["2026-10-9"], [20261009], [], ["x"] * 3])
def test_state_refuses_malformed_recorded_put_dates(recorded: Any) -> None:
    state = dict(_reserved_state())
    state.pop("integrity")
    state["metadata_put_utc_dates"] = recorded
    with pytest.raises(publisher.ZenodoPublisherError, match="metadata PUT dates"):
        publisher._validate_state_for_operation(publisher._seal_state(state))


def test_new_version_records_its_metadata_put_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    """The successor PUT is also a metadata write whose UTC dates must be recorded."""
    from tests.benchmark.test_zenodo_publisher_edge_cases import _new_version, _new_version_fixture

    monkeypatch.setattr(publisher, "_utc_today", _Clock("2026-10-09", "2026-10-10"), raising=False)
    state = _new_version(_new_version_fixture())
    assert state["metadata_put_utc_dates"] == ["2026-10-09", "2026-10-10"]
    publisher._validate_state_for_operation(state)
