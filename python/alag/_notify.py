"""Sends a short message when something happens to a run."""

import json
import urllib.parse
import urllib.request

TIMEOUT = 10  # seconds


def check(target):
    if target is None or callable(target):
        return
    if not isinstance(target, str):
        raise TypeError("notify must be a web address or a function taking (title, message)")
    parts = urllib.parse.urlsplit(target)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("notify must be a web address starting with https://, such as https://ntfy.sh/my-topic")


def send(target, title, message, details):
    """Raises if the message couldn't be sent."""
    if callable(target):
        target(title, message)
        return
    body, headers = _request(target, title, message, details)
    headers["User-Agent"] = "alag"  # some services refuse Python's default
    request = urllib.request.Request(target, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=TIMEOUT):
        pass


def _request(target, title, message, details):
    host = urllib.parse.urlsplit(target).hostname or ""
    both = f"{title}\n{message}".strip()
    if "ntfy" in host.split("."):
        # Headers can't carry every character, so an unusual title goes in the message.
        if title.isascii() and title.isprintable():
            return (message or title).encode(), {"Title": title}
        return both.encode(), {}
    if host == "hooks.slack.com":
        data = {"text": both}
    elif host in ("discord.com", "discordapp.com"):
        data = {"content": both[:2000]}
    else:
        data = {"title": title, "message": message, **details}
    return json.dumps(data, default=str).encode(), {"Content-Type": "application/json"}
