from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.url_security import UnsafeURLError, safe_request, validate_public_http_url


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def strict_public_check(monkeypatch):
    monkeypatch.delenv("HORIZON_ALLOW_NON_PUBLIC_URLS", raising=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://192.0.2.1/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[fe80::1]/",
        "http://[::]/",
        "http://[ff02::1]/",
        "http://[2001:db8::1]/",
    ],
)
def test_rejects_non_public_ip_destinations(url):
    with pytest.raises(UnsafeURLError, match="non-public"):
        _run(validate_public_http_url(url))


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/",
        "https://service.localhost./hook",
        "ftp://example.com/file",
        "https://user:secret@example.com/hook",
    ],
)
def test_rejects_unsafe_url_forms(url):
    with pytest.raises(UnsafeURLError):
        _run(validate_public_http_url(url))


def test_rejects_hostname_when_any_resolved_ip_is_private():
    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(return_value={"93.184.216.34", "10.0.0.2"}),
    ):
        with pytest.raises(UnsafeURLError, match="10.0.0.2"):
            _run(validate_public_http_url("https://example.com/hook"))


def test_accepts_public_ipv4_and_ipv6_dns_answers():
    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(return_value={"93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"}),
    ):
        assert _run(validate_public_http_url("https://example.com/hook"))


def test_redirect_is_validated_before_second_request():
    redirect = MagicMock(
        status_code=302,
        headers={"location": "http://127.0.0.1/admin"},
    )
    client = MagicMock()
    client.get = AsyncMock(return_value=redirect)

    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(side_effect=[{"93.184.216.34"}, {"127.0.0.1"}]),
    ):
        with pytest.raises(UnsafeURLError, match="non-public"):
            _run(safe_request(client, "GET", "https://example.com/start"))

    client.get.assert_awaited_once_with(
        "https://example.com/start", follow_redirects=False
    )


def test_public_relative_redirect_is_followed():
    redirect = MagicMock(status_code=301, headers={"location": "/next"})
    success = MagicMock(status_code=200, headers={})
    client = MagicMock()
    client.get = AsyncMock(side_effect=[redirect, success])

    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(return_value={"93.184.216.34"}),
    ):
        result = _run(safe_request(client, "GET", "https://example.com/start"))

    assert result is success
    assert client.get.await_args_list[1].args == ("https://example.com/next",)
    assert client.get.await_args_list[1].kwargs == {"follow_redirects": False}


@pytest.mark.parametrize("enabled", [False, True])
def test_fake_ip_dns_requires_explicit_opt_in(monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv("HORIZON_ALLOW_NON_PUBLIC_URLS", "1")
    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(return_value={"198.18.0.68", "198.19.255.254"}),
    ):
        if enabled:
            assert _run(validate_public_http_url("https://example.com/feed"))
        else:
            with pytest.raises(UnsafeURLError, match="non-public"):
                _run(validate_public_http_url("https://example.com/feed"))


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.1", "169.254.169.254", "192.168.1.1", "::1", "fc00::1"],
)
def test_fake_ip_opt_in_still_rejects_private_dns(monkeypatch, address):
    monkeypatch.setenv("HORIZON_ALLOW_NON_PUBLIC_URLS", "true")
    with patch(
        "src.url_security._resolve_hostname",
        new=AsyncMock(return_value={"198.18.0.68", address}),
    ):
        with pytest.raises(UnsafeURLError, match="non-public"):
            _run(validate_public_http_url("https://example.com/feed"))


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://198.18.0.68/",
        "http://[::1]/",
        "http://[fc00::1]/",
    ],
)
def test_fake_ip_opt_in_never_allows_non_public_ip_literals(monkeypatch, url):
    monkeypatch.setenv("HORIZON_ALLOW_NON_PUBLIC_URLS", "1")
    with pytest.raises(UnsafeURLError, match="non-public"):
        _run(validate_public_http_url(url))


@pytest.mark.parametrize("target", ["http://169.254.169.254/", "http://198.18.0.68/"])
def test_fake_ip_opt_in_rejects_unsafe_redirect_before_request(monkeypatch, target):
    monkeypatch.setenv("HORIZON_ALLOW_NON_PUBLIC_URLS", "1")
    client = MagicMock()
    client.get = AsyncMock(
        return_value=MagicMock(status_code=302, headers={"location": target})
    )
    with patch(
        "socket.getaddrinfo",
        return_value=[(2, 1, 6, "", ("198.18.0.68", 443))],
    ):
        with pytest.raises(UnsafeURLError, match="non-public"):
            _run(safe_request(client, "GET", "https://example.com/start"))
    assert client.get.await_count == 1
