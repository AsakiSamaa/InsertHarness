"""Keep a compatible stateless Responses prefix outside the kernel and public logs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from harness.runtime.llm import GatewayError
from harness.continuation import SECRET


_FILE = ".responses-history.json"


def _contains_secret(value):
    if isinstance(value, str):
        return bool(SECRET.search(value))
    if isinstance(value, list):
        return any(map(_contains_secret, value))
    if isinstance(value, dict):
        # Opaque ciphertext and JPEGs can coincidentally contain token-like substrings.
        return any(_contains_secret(v) for k, v in value.items() if k not in ("encrypted_content", "image_url"))
    return False


def _validate(messages, outputs):
    """Check assistant ordinals and require an answer for every local tool call."""
    pending = set()
    if not isinstance(messages, list) or not isinstance(outputs, list) or _contains_secret([messages, outputs]):
        raise ValueError("Invalid or sensitive history")
    turns = iter(outputs)
    encrypted = False
    photos = 0
    for message in messages[1:]:
        role = message["role"]
        if role == "tool":
            pending.remove(message["tool_call_id"])
        elif pending:
            raise ValueError("Interrupted tool call")
        elif role == "assistant":
            for item in next(turns):
                if item["type"] == "function_call":
                    pending.add(item["call_id"])
                elif item["type"] == "message" and item.get("role") != "assistant":
                    raise ValueError("Unexpected response role")
                elif item["type"] == "reasoning":
                    if not item.get("encrypted_content") or item.get("content"):
                        raise ValueError("No opaque reasoning")
                    encrypted = True
        elif role == "user":
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part["type"] == "image_url":
                        if not part["image_url"]["url"].startswith("data:image/jpeg;base64,"):
                            raise ValueError("Unexpected image source")
                        photos += 1
                    elif part["type"] != "text":
                        raise ValueError("Unexpected user content")
        else:
            raise ValueError("Unexpected history role")
    if pending or next(turns, None) is not None or not encrypted:
        raise ValueError("Incomplete Responses history")
    return photos


class ResponseHistory:
    """Adapt only model input. The episode executes exclusively the newly returned reply."""

    def __init__(self, gateway, conv, tools, event):
        self.gateway, self.conv, self.event = gateway, conv, event
        identity = json.dumps([gateway.url, gateway.model, tools], sort_keys=True)
        self.signature = hashlib.sha256(identity.encode()).hexdigest()
        self.prefix = []
        self.turns = self.photos = self.size = 0
        self.changed = False

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def restore(self, run: Path):
        path = run / _FILE
        try:
            stat = path.lstat()
            if (path.is_symlink() or not path.is_file() or stat.st_uid != os.getuid()
                    or stat.st_mode & 0o077 or stat.st_size > self.conv.bytes_max):
                return False
            record = json.loads(path.read_bytes())
            prefix, outputs = record["messages"], record["outputs"]
            if record["signature"] != self.signature or prefix[0] != self.conv.messages[0]:
                return False
            self.photos = _validate(prefix, outputs)
            self.size = stat.st_size
            if not self._fits():
                return False
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration):
            return False
        self.prefix, self.turns = prefix, len(outputs)
        # ResponsesGateway indexes output arrays by assistant ordinal in the request.
        self.gateway.outputs.extend(outputs)
        return True

    def _fits(self):
        count, size = self.conv.live_counts()
        return count + self.photos <= self.conv.images_max and size + self.size <= self.conv.bytes_max

    def _discard(self, reason):
        del self.gateway.outputs[:self.turns]
        self.changed = bool(self.gateway.outputs)
        self.prefix = []
        self.turns = 0
        self.event(dict(kind="history_fallback", reason=reason))

    def ask(self, messages, tools, **kwargs):
        if self.prefix:
            if not self._fits():
                self._discard("image_budget")
            else:
                try:
                    return self.gateway.ask(self.prefix + messages[1:], tools, **kwargs)
                except GatewayError as exc:
                    # Only retry a definitively rejected request. No local tool has run.
                    if exc.status not in (400, 413, 422):
                        raise
                    self._discard("request_rejected")
        return self.gateway.ask(messages, tools, **kwargs)

    def save(self, run: Path):
        if self.conv.dropped or self.changed or len(self.gateway.outputs) <= self.turns:
            return False
        messages = self.conv.wire()
        if self.prefix:
            messages = self.prefix + messages[1:]
        # Native assistant items come entirely from outputs. Do not duplicate reasoning text.
        messages = [{"role": "assistant"} if m["role"] == "assistant" else m for m in messages]
        try:
            _validate(messages, self.gateway.outputs)
        except (ValueError, KeyError, StopIteration):
            return False
        data = json.dumps(dict(signature=self.signature, messages=messages, outputs=self.gateway.outputs),
                          ensure_ascii=False)
        if len(data.encode()) > self.conv.bytes_max:
            return False
        tmp = NamedTemporaryFile(dir=run, delete=False, mode="w", encoding="utf-8")
        try:
            with tmp:
                tmp.write(data)
            os.replace(tmp.name, run / _FILE)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return True
