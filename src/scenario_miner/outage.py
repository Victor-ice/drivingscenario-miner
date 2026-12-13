"""Fault injection for the pipeline demo: take the database route down for real.

The pipeline reaches Postgres through toxiproxy; disabling the proxy closes its listening
port, so the pipeline's next connection is refused by the network, not by our own code.
Every failure this causes is labelled "(simulated outage)" in the pipeline's output.
"""

from typing import Protocol

import httpx


class Outage(Protocol):
    def disable(self) -> None:
        """Take the database route down."""
        ...

    def enable(self) -> None:
        """Bring it back (must be safe to call when it is already up)."""
        ...


class ToxiproxyOutage:
    """Toggles one toxiproxy proxy through its HTTP API (POST /proxies/<name>)."""

    def __init__(self, api_url: str, proxy: str = "postgres", timeout: float = 5.0):
        self.api_url = api_url.rstrip("/")
        self.proxy = proxy
        self.timeout = timeout

    def _set_enabled(self, enabled: bool) -> None:
        response = httpx.post(
            f"{self.api_url}/proxies/{self.proxy}",
            json={"enabled": enabled},
            timeout=self.timeout,
        )
        response.raise_for_status()

    def is_enabled(self) -> bool:
        response = httpx.get(f"{self.api_url}/proxies/{self.proxy}", timeout=self.timeout)
        response.raise_for_status()
        return bool(response.json()["enabled"])

    def disable(self) -> None:
        self._set_enabled(False)

    def enable(self) -> None:
        self._set_enabled(True)


class NoOutage:
    """The default: normal runs never touch the proxy."""

    def disable(self) -> None:
        pass

    def enable(self) -> None:
        pass
