"""One way to GET a page somebody else chose (an agent, a search result, a feed, a page's own og:image tag): plain
http(s) to a public address, with every redirect hop checked. Following redirects unchecked would let a permitted
first hop 302 to http://169.254.169.254/ and reach the instance metadata service."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urljoin, urlsplit

import httpx

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_MAX_REDIRECT_HOPS = 5
_IPV4_EMBEDDING_NETS = (ipaddress.ip_network("::/96"), ipaddress.ip_network("64:ff9b::/96"))


class NotPublicError(Exception):
    """The URL, or a page it redirects to, is not plain http(s) on a public address."""


def _resolve_addresses(host: str) -> list[str]:
    """Every address `host` resolves to. Split out so tests can stub resolution instead of
    depending on real DNS."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def _is_public_address(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        # An IPv6 form that carries an IPv4 address reaches that address: ::ffff:a.b.c.d, the
        # deprecated ::a.b.c.d and NAT64's 64:ff9b::a.b.c.d. is_global judged the last two as IPv6.
        embedded = ip.ipv4_mapped
        if embedded is None and any(ip in net for net in _IPV4_EMBEDDING_NETS):
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        ip = embedded or ip
    # is_global also refuses the shared/carrier-grade range 100.64.0.0/10 (Tailscale's MagicDNS among
    # it), which none of the is_private/is_loopback/is_link_local flags cover.
    return ip.is_global and not ip.is_multicast


async def require_public(url: str) -> None:
    """Raise NotPublicError unless `url` is a plain http(s) URL whose host resolves ONLY to public addresses; a host
    that does not resolve raises OSError, like any unreachable page.

    A pre-flight check, so a host that re-resolves between the check and the connect (DNS rebinding) is out of
    scope; the point is to stop the ordinary cases: localhost, RFC1918 and link-local metadata endpoints."""
    parts = urlsplit(url)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES or not parts.hostname:
        raise NotPublicError(f"'{url}' is not an http(s) URL with a host")
    addresses = await asyncio.to_thread(_resolve_addresses, parts.hostname)
    if not addresses or not all(_is_public_address(a) for a in addresses):
        raise NotPublicError(f"'{url}' resolves to a non-public address")


@asynccontextmanager
async def open_public(client: httpx.AsyncClient, url: str) -> AsyncIterator[httpx.Response]:
    """The streamed response of `url` after its redirects. `client` must not follow redirects itself. Nothing here
    bounds the whole read (httpx's timeout is per read, so a server trickling bytes never trips it): callers wrap
    it in asyncio.timeout."""
    current = url
    for _ in range(_MAX_REDIRECT_HOPS + 1):
        await require_public(current)
        async with client.stream("GET", current) as resp:
            location = resp.headers.get("location", "") if resp.is_redirect else ""
            if not location:
                yield resp
                return
        current = urljoin(current, location)
    raise httpx.TooManyRedirects(f"'{url}' redirects more than {_MAX_REDIRECT_HOPS} times")
