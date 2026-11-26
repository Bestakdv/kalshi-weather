"""Standalone ntfy publisher. Imports nothing from the rest of kweather."""

from kweather.ntfy.client import NtfyClient, SendResult

__all__ = ["NtfyClient", "SendResult"]
