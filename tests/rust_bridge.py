"""The Rust code behind the interfaces that the Python tests use.

With this, the tests of the Python repository run unchanged and check Rust instead. Every method
here passes a call on to examples/bridge.rs. What Rust cannot be asked is skipped with the reason,
so that it never counts as passed.
"""

import asyncio
import ctypes
import importlib.util
import json
import shlex
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import pytest

from engine_app.contracts.backend import (
    BackendMemory, Capabilities, ModelInfo, RowProgress, StepResult)
from engine_app.contracts.enums import FinishReason, PressureLevel
from engine_app.contracts.errors import (
    AllocationFailed, BackendError, CapacityExceeded, PromptRejected, UnknownGroup, UnknownRow)
from engine_app.contracts.memory import HOST, MIB, UNIFIED, CacheGeometry, Pool, PoolCapacity
from engine_app.contracts.platform import (
    AppPaths, MemoryReading, PressureEvent, PressureMarks)

RELEASE = Path(__file__).resolve().parents[1] / "target" / "release"
NAME = {"darwin": "libbridge.dylib", "win32": "bridge.dll"}.get(sys.platform, "libbridge.so")
NOT_IN_RUST = "Rust has no such part: "
BY_DESIGN = "Rust by design: "
FIRST_SIGNAL_S = 3.0
BEAT_S = 0.5
_library = None
calls = 0
"""How often Rust was asked. A test that never asks it says nothing about Rust."""


def call(name, **fields):
    global _library, calls
    calls += 1
    if _library is None:
        _library = ctypes.CDLL(str(RELEASE / "examples" / NAME))
        _library.bridge_call.argtypes = [ctypes.c_char_p]
        _library.bridge_call.restype = ctypes.c_void_p
        _library.bridge_free.argtypes = [ctypes.c_void_p]
        _library.bridge_free.restype = None
    pointer = _library.bridge_call(json.dumps({"call": name, **fields}).encode())
    try:
        answer = json.loads(ctypes.string_at(pointer))
    finally:
        _library.bridge_free(pointer)
    if "error" in answer:
        raise RustError(answer["error"])
    return answer["value"]


class RustError(Exception):
    pass


def translated(problem):
    """The kind of a Rust error. Rust has only messages."""
    text = str(problem)
    kinds = {
        AllocationFailed: "alloc|exceeds budget|exceeds memory budget|insufficient memory|oversized safetensors"
                          "|insufficient gguf",
        CapacityExceeded: "capacity|invalid prompt|invalid or oversized|invalid chunk",
        PromptRejected: "template|in render",
        UnknownGroup: "unknown group|chunk or group",
        UnknownRow: "unknown row|unknown gguf row",
    }
    for kind, words in kinds.items():
        if re.search(words, text, re.IGNORECASE):
            return kind(text)
    if "No such file" in text:
        text += ": the model does not exist"
    return BackendError(text)


def device_call(name, **fields):
    try:
        return call(name, **fields)
    except RustError as problem:
        error = translated(problem)
    raise error


class RustBackend:
    """A model adapter of Rust. Rust makes a group when its first row arrives."""

    def __init__(self, name):
        self.name, self.device, self.facts = name, None, {}
        self.names, self.groups, self.numbers = {}, {}, 0

    def __getattr__(self, name):
        pytest.skip(NOT_IN_RUST + f"the Python attribute {name}")

    def device_pools(self):
        return ()

    def load(self, model, budgets):
        where = {"alias": model.alias, "backend": self.name, "path": str(model.path),
                 "revision": model.revision}
        budget = budgets.get(UNIFIED, 8192 * MIB)
        self.device, facts = device_call("load", model=where, budget=budget)
        cells = facts["cells"]
        pool = f"cells:{UNIFIED}" if cells else UNIFIED
        geometry = CacheGeometry("cells" if cells else "dense", facts["bytes_per_token"],
                                 facts["block"], pool)
        size = (cells or 0) * facts["bytes_per_token"]
        self.pool = pool
        return ModelInfo(model.alias, facts["context"], geometry,
                         Pool(pool, "cells", size, size) if cells else None)

    def capabilities(self):
        rows = 32 if self.name == "mlx" else 64
        return Capabilities(rows, 8, dynamic_chunk=True, mixed_step=True)

    def tokenizer(self):
        return RustTokenizer(self)

    def create_group(self, group):
        if group in self.groups:
            raise CapacityExceeded("the group exists")
        self.groups[group] = {}

    def add_row(self, group, row):
        rows = self._group(group)
        # Rust has to refuse a name that is in use, so it gets the same number again.
        number = rows.get(row.request_id)
        if number is None:
            self.numbers = number = self.numbers + 1
        sampling = (row.sampling.temperature, row.sampling.top_p)
        if min(row.prompt, default=0) < 0:
            raise CapacityExceeded("Rust tokens are never negative")
        device_call("insert", device=self.device, group=group, id=number,
                    prompt=row.prompt, reply=row.max_output_tokens, sampling=sampling,
                    stop=sorted(row.end_token_ids))
        rows[row.request_id] = number
        self.names[number] = row.request_id

    def step(self, group, chunk_tokens):
        rows = self._group(group)
        if not rows:
            return StepResult()
        found = device_call("step", device=self.device, group=group, chunk=chunk_tokens)
        result = []
        for number, consumed, tokens, finish in found:
            name = self.names[number]
            if finish:
                device_call("remove", device=self.device, group=group, id=number)
                del rows[name]
            result.append(RowProgress(name, consumed, tuple(tokens),
                                      FinishReason(finish) if finish else None))
        return StepResult(tuple(result))

    def remove_rows(self, group, rows):
        known = self._group(group)
        for name in rows:
            if name not in known:
                raise UnknownRow(name)
        for name in rows:
            device_call("remove", device=self.device, group=group, id=known.pop(name))

    def destroy_group(self, group):
        self.remove_rows(group, list(self._group(group)))
        del self.groups[group]

    def _group(self, group):
        if group not in self.groups:
            raise UnknownGroup(group)
        return self.groups[group]

    def release_unused(self):
        device_call("release_unused", device=self.device)

    def synchronize(self):
        """Rust waits for the device inside every call."""

    def measure(self):
        active, live, reusable, peak = device_call("measure", device=self.device)
        return BackendMemory({UNIFIED: active}, {UNIFIED: reusable}, {UNIFIED: peak},
                             {self.pool: live})

    def close(self):
        if self.device is not None:
            call("close", device=self.device)
        self.device, self.groups = None, {}


def tokenizer_of(library_tokenizer):
    """For tests that make only the tokenizer. In Rust it comes with its model."""
    from engine_app.contracts.requests import ModelRef

    backend = RustBackend("mlx")
    backend.load(ModelRef("tiny", "mlx", Path(library_tokenizer.name_or_path), "0"), {})
    return backend.tokenizer()


class RustTokenizer:
    def __init__(self, backend):
        self.backend = backend

    @property
    def end_token_ids(self):
        return frozenset(device_call("end_tokens", device=self.backend.device))

    def render(self, messages):
        return device_call("render", device=self.backend.device,
                           messages=[(m.role, m.content) for m in messages])

    def detokenizer(self):
        return RustText(self.backend.device)


class RustText:
    """Decodes as the Rust worker does."""

    def __init__(self, device):
        self.device, self.tokens, self.shown = device, [], 0

    def add(self, token):
        self.tokens.append(token)
        full = device_call("decode", device=self.device, tokens=self.tokens)
        text, self.shown = call("new_text", full=full, shown=self.shown)
        return text

    def finish(self):
        return ""


class RustPlatform:
    def __init__(self, *real_or_fake, separate_gpu=False, **parts):
        if real_or_fake and not isinstance(real_or_fake[0], (Path, str)) or parts:
            pytest.skip(NOT_IN_RUST + "recorded or simulated system calls")
        self.machine, self.sensor = call("machine"), call("sensor")
        self.pool = HOST if separate_gpu else UNIFIED

    @property
    def pressure_source(self):
        return "estimated" if self.machine["estimated"] else "native"

    def pools(self):
        return (PoolCapacity(self.pool, "host" if self.pool == HOST else "unified",
                             self.machine["total"]),)

    def pressure_marks(self):
        """Found by asking Rust about every percentage."""
        critical = next(p for p in range(100) if after(FRESH, 0, p)["level"] != "critical")
        low = next(p for p in range(100) if after(FRESH, 0, p)["level"] == "normal")
        return PressureMarks(low, critical, next(p for p in range(100) if recovers(p)))

    def read_memory(self):
        seen = call("sample", sensor=self.sensor)
        available = {} if seen["available"] is None else {self.pool: seen["available"]}
        return MemoryReading(time.monotonic(), seen["footprint"], available)

    async def pressure_events(self):
        if self.pressure_source == "estimated":
            return
        read = lambda: call("sample", sensor=self.sensor)["signal"]
        late = time.monotonic() + FIRST_SIGNAL_S
        while read() is None and time.monotonic() < late:
            await asyncio.sleep(0.05)
        while seen := read():
            age, level = seen
            yield PressureEvent(time.monotonic() - age / 1000, PressureLevel(level))
            await asyncio.sleep(BEAT_S)

    def paths(self):
        data = Path(self.machine["data"])
        pytest.skip(BY_DESIGN + f"everything is in one folder, {data}")

    def write_private(self, path, data):
        try:
            call("write_private", path=str(path), data=list(data))
        except RustError as problem:
            raise PermissionError(str(problem)) from None

    def is_private(self, path):
        return call("is_private", path=str(path))

    def stop_process(self, pid, grace_s):
        call("stop_process", pid=pid, grace_s=grace_s)


SYSTEMS = {"linux": "Linux", "macos": "macOS", "windows": "Windows"}


def platform_for(system):
    here = {"darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)

    class ThisPlatform(RustPlatform):
        def __init__(self, *arguments, **parts):
            super().__init__(*arguments, **parts)
            if system != here:
                pytest.skip(f"needs {SYSTEMS[system]}")

    return ThisPlatform


FRESH = {"level": "normal", "since": 0, "healthy": 0, "last": None}


def after(state, now, available, stale=False, within=True, native="normal", trial=False):
    """The recovery state after one reading."""
    return call("recover", recovery=state, now=now, available=available, stale=stale,
                within=within, native=native, trial_admitted=trial)


def recovers(percent):
    """Whether five readings like this end a constrained state."""
    state = after(FRESH, 0, 10)
    for now in range(250, 1501, 250):
        state = after(state, now, percent)
    return state["level"] == "trial"


def on_the_cpu():
    """Small models must give the same numbers on every machine, as in the Python tests."""
    file = Path(tempfile.mkdtemp(prefix="rust-tests-")) / "python"
    script = file.with_name("adapter.py")
    script.write_text("import sys\nimport mlx.core as mx\nmx.set_default_device(mx.cpu)\n"
                      "exec(compile(sys.argv[-1], 'adapter', 'exec'))\n")
    # Rust starts it with: -I -u -c CODE. A #! line with Python itself allows no space in its path.
    file.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -Iu {shlex.quote(str(script))} "$@"\n')
    file.chmod(0o700)
    return str(file)


def install():
    """Replace the Python parts before any test module imports them."""
    from dataclasses import replace

    import rust_scheduler
    from engine_app.backends.llamacpp import plugin as llamacpp
    from engine_app.backends.mlx import backend as mlx_backend, tokenizer as mlx_tokenizer
    from engine_app.backends.mlx import plugin as mlx
    from engine_app.platforms.linux import adapter as linux, plugin as linux_plugin
    from engine_app.platforms.macos import adapter as macos, plugin as macos_plugin
    from engine_app.platforms.windows import adapter as windows, plugin as windows_plugin

    os.environ.setdefault("LLAMA_PYTHON", sys.executable)
    if os.environ.get("ENGINE_TEST_MLX_DEVICE") == "gpu" or os.name == "nt":
        os.environ.setdefault("MLX_PYTHON", sys.executable)
    else:
        os.environ["MLX_PYTHON"] = on_the_cpu()
    for module, name in ((mlx, "mlx"), (llamacpp, "llamacpp")):
        module.create = lambda name=name: RustBackend(name)
        module.PLUGIN = replace(module.PLUGIN, create=module.create)
    rust_scheduler.install()
    mlx_tokenizer.MlxTokenizer = tokenizer_of
    mlx_backend.MlxBackend = lambda: RustBackend("mlx")
    if importlib.util.find_spec("llama_cpp"):
        from engine_app.backends.llamacpp import backend as llamacpp_backend

        llamacpp_backend.LlamaCppBackend = lambda: RustBackend("llamacpp")
    for module, plugin, name in ((linux, linux_plugin, "LinuxPlatform"),
                                 (macos, macos_plugin, "MacPlatform"),
                                 (windows, windows_plugin, "WindowsPlatform")):
        ours = platform_for(plugin.PLUGIN.name)
        setattr(module, name, ours)
        plugin.create = lambda *, separate_gpu=False, ours=ours: ours(separate_gpu=separate_gpu)
        plugin.PLUGIN = replace(plugin.PLUGIN, create=plugin.create)
