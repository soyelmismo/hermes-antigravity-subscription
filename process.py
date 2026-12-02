"""Cross-platform process, OS support, and isolated workspace management for Antigravity."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Marker scheme for Antigravity local provider
AGY_MARKER_BASE_URL = "agy://local"

# Known OAuth token basenames. agy1.2 renamed the fallback file from
# antigravity-oauth-token to jetski-standalone-oauth-token (issue #1),
# so both must resolve. Order is new-first: an upgraded user (1.1 -> 1.2)
# has BOTH files in the same directory, because 1.2 does not remove the
# old one, and 1.2 reads only the new name — so when both coexist the new
# name is authoritative. Resolving the stale legacy file there would
# authenticate (size > 10) a token that agy 1.2 ignores. Legacy-only 1.1
# users are unaffected: the new file simply does not exist and the scan
# falls through to the legacy name.
_TOKEN_FILENAMES = ("jetski-standalone-oauth-token", "antigravity-oauth-token")


def _is_existing_file(path: str | Path) -> bool:
    """True if path is a regular file, treating any OS error as absent.

    Candidate discovery walks directories that may be unreadable to the
    current user (Path.home() of another account, /root under a
    non-root runner). pathlib's is_file() only swallows part of the
    OSError family, so a PermissionError on stat() escaped and aborted
    the whole scan instead of just skipping that candidate.
    """
    try:
        return Path(path).is_file()
    except OSError:
        return False


# --- Native media-attach permissions -----------------------------------------
#
# agy's headless mode auto-denies read_file/view_file unless settings.json
# carries an explicit per-target rule (`read_file(<abs path>)`, verified from
# agy's own stderr guidance: "a tool required the read_file permission that
# headless mode cannot prompt for"). The file is read ONLY at process spawn,
# so callers must (re)write it before spawning any worker that will serve a
# turn referencing new media paths.

import json as _json

_MEDIA_RULE_TOOLS = ("read_file", "view_file")


def read_media_rules(isolated_gemini_dir: str | Path) -> frozenset[str]:
    """The media rules currently present in the isolated settings.json."""
    settings_path = Path(isolated_gemini_dir) / "settings.json"
    try:
        settings = _json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    allow = settings.get("permissions", {}).get("allow", [])
    if not isinstance(allow, list):
        return frozenset()
    return frozenset(str(rule) for rule in allow)


def write_media_read_permissions(
    isolated_gemini_dir: str | Path, paths: "set[str] | frozenset[str]"
) -> frozenset[str]:
    """Merge ``read_file(<path>)`` / ``view_file(<path>)`` rules for *paths*.

    Rules accumulate: an earlier turn's paths stay allowed so a resumed
    conversation can re-read an old attachment. Atomic replace; returns the
    full media-rule set now present in the file.
    """
    settings_path = Path(isolated_gemini_dir) / "settings.json"
    try:
        settings = _json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    if not isinstance(settings, dict):
        settings = {}
    permissions = settings.get("permissions")
    if not isinstance(permissions, dict):
        permissions = {}
    allow = permissions.get("allow")
    if not isinstance(allow, list):
        allow = []
    existing = {str(rule) for rule in allow}
    for path in paths:
        for tool in _MEDIA_RULE_TOOLS:
            rule = f"{tool}({path})"
            if rule not in existing:
                allow.append(rule)
                existing.add(rule)
    permissions["allow"] = allow
    settings["permissions"] = permissions
    tmp_path = settings_path.with_suffix(".json.tmp")
    tmp_path.write_text(_json.dumps(settings, indent=1), encoding="utf-8")
    os.replace(tmp_path, settings_path)
    return read_media_rules(isolated_gemini_dir)


_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _no_window() -> dict[str, Any]:
    """Popen kwargs that keep a background console child from opening a window on Windows.

    A GUI-hosted Hermes (no console of its own) otherwise gets a visible
    console for every console-subsystem child (agy, cmdkey, taskkill).
    """
    return {"creationflags": _CREATE_NO_WINDOW} if os.name == "nt" else {}


def _own_process_group() -> dict[str, Any]:
    """Popen kwargs for background processes in a group we can kill cleanly.

    On Linux the child also gets PR_SET_PDEATHSIG(SIGKILL): if the hosting
    Hermes worker dies without running the plugin's cleanup (crash, dispatcher
    kill), the kernel terminates agy instead of leaving it reparented to init,
    holding its request open and its memory (issue #50). The preexec_fn
    re-checks the parent after fork to close the classic PDEATHSIG race where
    the parent dies between fork and prctl.
    """
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) | _CREATE_NO_WINDOW}
    kwargs: dict[str, Any] = {"start_new_session": True}
    if sys.platform == "linux":
        kwargs["preexec_fn"] = _pdeathsig_preexec(os.getpid())
    return kwargs


_PR_SET_PDEATHSIG = 1  # Linux prctl(2) option: signal delivered on parent death


def _pdeathsig_preexec(parent_pid: int) -> Any:
    """Build a preexec_fn that SIGKILLs the child when its parent disappears."""

    def _set_pdeathsig() -> None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            # Parent died between fork() and prctl(): we are already orphaned,
            # so kill ourselves instead of surviving one generation (issue #50).
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), signal.SIGKILL)
        except Exception:
            # Best effort only: a preexec failure must not block the spawn.
            pass

    return _set_pdeathsig


# Processes this host owns, so a normal interpreter exit never orphans agy
# even when client close() paths are skipped (issue #50).
_TRACKED_PROCS: set[subprocess.Popen] = set()
_TRACKED_LOCK = threading.Lock()


def register_tracked_process(proc: subprocess.Popen) -> None:
    with _TRACKED_LOCK:
        _TRACKED_PROCS.add(proc)


def unregister_tracked_process(proc: subprocess.Popen) -> None:
    with _TRACKED_LOCK:
        _TRACKED_PROCS.discard(proc)


def _terminate_tracked_processes() -> None:
    with _TRACKED_LOCK:
        snapshot = list(_TRACKED_PROCS)
        _TRACKED_PROCS.clear()
    for proc in snapshot:
        if proc.poll() is None:
            try:
                terminate_process(proc)
            except Exception:
                # The exit hook must never abort on one stubborn child:
                # keep killing the rest (issue #50).
                logger.exception("Failed to terminate tracked process %s", proc.pid)


atexit.register(_terminate_tracked_processes)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Kill process and every descendant: taskkill /F /T on Windows, killpg on POSIX."""
    if proc.poll() is not None:
        unregister_tracked_process(proc)
        return
    if os.name == "nt":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                **_no_window(),
            )
        unregister_tracked_process(proc)
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — the nt branch above never reaches this line
    except (ProcessLookupError, PermissionError, AttributeError):
        with contextlib.suppress(Exception):
            proc.kill()
    unregister_tracked_process(proc)
    # A killed child lingers as a defunct zombie until reaped (issue #50:
    # a [agy] <defunct> was observed living 33 minutes under a live worker).
    with contextlib.suppress(Exception):
        proc.wait(timeout=2)


def terminate_process(proc: subprocess.Popen) -> None:
    """Attempt graceful termination, falling back to process-tree kill."""
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:
        _kill_process_tree(proc)
    unregister_tracked_process(proc)


_DEFAULT_STDERR_LIMIT = 64 * 1024  # 64 KiB of text


class StderrDrainer:
    """Continuously drains a subprocess stderr in a daemon thread, retaining a bounded tail."""

    def __init__(self, proc: subprocess.Popen, max_chars: int = _DEFAULT_STDERR_LIMIT) -> None:
        self._proc = proc
        self._max_chars = max(0, int(max_chars))
        self._lock = threading.Lock()
        self._buffer: deque[str] = deque()
        self._buffered_chars = 0
        self._thread: threading.Thread | None = None

    def start(self) -> StderrDrainer:
        stream = getattr(self._proc, "stderr", None)
        if stream is None or not hasattr(stream, "read") or not callable(stream.read):
            return self

        thread = threading.Thread(
            target=self._drain_loop,
            name="agy-stderr-drainer",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self

    def _drain_loop(self) -> None:
        stream = getattr(self._proc, "stderr", None)
        if stream is None:
            return
        while True:
            try:
                chunk = stream.read(4096)
            except Exception:
                break
            if not chunk or not isinstance(chunk, str):
                break

            with self._lock:
                if len(chunk) >= self._max_chars:
                    self._buffer.clear()
                    self._buffer.append(chunk[-self._max_chars:])
                    self._buffered_chars = self._max_chars
                else:
                    self._buffer.append(chunk)
                    self._buffered_chars += len(chunk)
                    while self._buffer and (self._buffered_chars - len(self._buffer[0])) >= self._max_chars:
                        popped = self._buffer.popleft()
                        self._buffered_chars -= len(popped)

    def get_tail(self, timeout: float = 1.0) -> str:
        """Wait briefly for the drainer thread to complete and return the accumulated tail."""
        if (
            self._thread is not None
            and self._thread.is_alive()
            and threading.current_thread() != self._thread
            and getattr(self._proc, "poll", lambda: None)() is not None
        ):
            self._thread.join(timeout=max(0.0, float(timeout)))

        with self._lock:
            text = "".join(self._buffer)
            if len(text) > self._max_chars:
                return text[-self._max_chars:]
            return text


def start_stderr_drainer(proc: subprocess.Popen, max_chars: int = _DEFAULT_STDERR_LIMIT) -> StderrDrainer:
    """Create and start a daemon StderrDrainer. Attached to proc only if a thread starts."""
    drainer = StderrDrainer(proc, max_chars=max_chars)
    drainer.start()
    if drainer._thread is not None:
        with contextlib.suppress(Exception):
            proc._stderr_drainer = drainer
    return drainer


def resolve_agy_command() -> str:
    """Find the path to the official `agy` binary across platforms."""
    for var in ("ANTIGRAVITY_COMMAND", "AGY_CLI_PATH", "ANTIGRAVITY_CLI_PATH"):
        if val := os.getenv(var, "").strip():
            p = Path(val)
            if _is_existing_file(p) and (os.name == "nt" or os.access(val, os.X_OK)):
                return val

    # Check PATH (shutil.which checks PATHEXT on Windows, e.g. agy.exe)
    if path := shutil.which("agy"):
        return path

    binary_name = "agy.exe" if os.name == "nt" else "agy"
    candidates = [
        Path.home() / ".gemini" / "antigravity-cli" / "bin" / binary_name,
        Path.home() / ".local" / "bin" / binary_name,
        Path("/root/.local/bin") / binary_name,
        Path("/usr/local/bin") / binary_name,
        Path("/usr/bin") / binary_name,
    ]
    if os.name == "nt":
        if localappdata := os.getenv("LOCALAPPDATA"):
            candidates.append(Path(localappdata) / "Programs" / "agy" / binary_name)
            candidates.append(Path(localappdata) / "Microsoft" / "WinGet" / "Links" / binary_name)

    for candidate in candidates:
        if _is_existing_file(candidate) and (os.name == "nt" or os.access(candidate, os.X_OK)):
            return str(candidate)

    return "agy"


def resolve_config_dir_from_api_key(api_key: str | None) -> str | None:
    """Extract an explicit agy config directory from a pooled ``api_key``, or None.

    Hermes' credential pool passes each entry's ``access_token`` via ``api_key``
    on initial client creation and ``_swap_credential`` rotation. Placeholders
    (``"antigravity-directsdk"``, ``"antigravity-subscription-directsdk"``)
    return None so default env/HOME discovery runs; filesystem paths or
    ``config_dir:<path>`` values return the expanded directory path.
    """
    if not isinstance(api_key, str):
        return None
    raw = api_key.strip()
    if not raw:
        return None
    if raw.lower().startswith("config_dir:"):
        target = raw.split(":", 1)[1].strip()
        return str(Path(target).expanduser()) if target else None
    if raw.startswith(("~/", "~\\", "./", "../", ".\\", "..\\")) or os.path.isabs(raw):
        return str(Path(raw).expanduser())
    if os.sep in raw or (os.altsep and os.altsep in raw):
        expanded = Path(raw).expanduser()
        if expanded.is_dir():
            return str(expanded)
    return None


def resolve_real_token_path(config_dir: str | Path | None = None) -> Path | None:
    """Locate the authentic Antigravity OAuth token on the host.

    An explicit ``config_dir`` (or ``ANTIGRAVITY_CONFIG_DIR``) is an override,
    not a hint: when set to a directory without a token, it fails closed and
    implicit locations are not consulted.
    """
    explicit_dir = str(config_dir).strip() if config_dir is not None else ""
    token_dir = explicit_dir or os.getenv("ANTIGRAVITY_CONFIG_DIR", "").strip()
    if token_dir:
        config_path = Path(token_dir).expanduser()
        for filename in _TOKEN_FILENAMES:
            explicit = config_path / filename
            if _is_existing_file(explicit):
                return explicit
        return None

    home_base = Path.home() / ".gemini" / "antigravity-cli"
    root_base = Path("/root/.gemini/antigravity-cli")
    candidates = [home_base / name for name in _TOKEN_FILENAMES]
    # Last resort for containers/sudo contexts where HOME does not point
    # at the account that ran `agy`. All home candidates win over any
    # /root fallback so a stale /root legacy token never beats the user's
    # current token. Skip the extra stat when HOME already is /root.
    if root_base != home_base:
        candidates += [root_base / name for name in _TOKEN_FILENAMES]
    for candidate in candidates:
        if _is_existing_file(candidate):
            return candidate
    return None


def sync_isolated_token(
    isolated_home: str | Path,
    config_dir: str | Path | None = None,
) -> bool:
    """Point the isolated home's oauth token at the REAL token, freshly.

    Multiple agy processes share one Google account (the user's own `agy`
    sessions, other Hermes providers). Whoever refreshes last wins, and a
    worker spawned against a stale copy dies with "You are not logged into
    Antigravity" (observed 2026-11-11 in hermes_agy_* homes). A symlink
    follows the real file automatically, so this only relinks when the link
    went stale or the layout fell back to a hardlink/copy.
    """
    real_token = (
        resolve_real_token_path(config_dir=config_dir)
        if config_dir is not None
        else resolve_real_token_path()
    )
    if not real_token or not _is_existing_file(real_token):
        return False
    isolated_token = (
        Path(isolated_home) / ".gemini" / "antigravity-cli" / real_token.name
    )
    try:
        isolated_token.parent.mkdir(parents=True, exist_ok=True)
        if isolated_token.is_symlink():
            if isolated_token.resolve() == Path(real_token).resolve():
                return True
            with contextlib.suppress(OSError):
                isolated_token.unlink()
        elif isolated_token.exists() and isolated_token.resolve() == Path(real_token).resolve():
            return True  # hardlink to the same inode: always current
        if isolated_token.is_file():
            # An agy refresh writes a NEW file at the real path, so a copy
            # lags behind; identical bytes need no rewrite.
            if isolated_token.read_bytes() == Path(real_token).read_bytes():
                return True
        tmp_link = isolated_token.with_name(isolated_token.name + ".sync.tmp")
        try:
            os.symlink(real_token, tmp_link)
            os.replace(tmp_link, isolated_token)
        except OSError:
            if tmp_link.exists():
                with contextlib.suppress(OSError):
                    tmp_link.unlink()
            shutil.copy2(real_token, isolated_token)
        return True
    except OSError:
        return False


def _windows_credential_present() -> bool:
    """True if agy's Windows Credential Manager entry exists.

    On Windows agy stores its session in the Credential Manager
    (target ``gemini:antigravity``) instead of an oauth token file. `cmdkey /list`
    prints only target metadata, never the secret.
    """
    try:
        # Bytes, not text: cmdkey prints in the console/OEM code page, so nothing is decoded.
        out = subprocess.run(["cmdkey", "/list:gemini:antigravity"], capture_output=True, timeout=3, check=False,
                             **_no_window())
    except (OSError, subprocess.SubprocessError):  # missing cmdkey, TimeoutExpired
        return False
    # Fail closed on a failing cmdkey; the listed target keeps the casing it was stored with.
    return out.returncode == 0 and b"gemini:antigravity" in (out.stdout or b"").lower()


# Ground truth for agy's Linux credential: the reporter's sanitized live dump
# from an active agy session (issue #1 comment, 2026-09-26, RvbbenSN), which
# follows the zalando/go-keyring convention — label
# "Password for '<username>' on '<service>'" and attributes
# {'service': 'gemini', 'username': 'antigravity',
#  'xdg:schema': 'org.freedesktop.Secret.Generic'}. The pair also mirrors the
# Windows Credential Manager target ``gemini:antigravity`` from PR #2. Both
# constants are injected into the secret-tool argv, its stderr markers and the
# fallback script, so they cannot drift apart.
_KEYRING_SERVICE = "gemini"
_KEYRING_USERNAME = "antigravity"

_SECRET_TOOL_BINARY = "secret-tool"
# `search --all service <s> username <u>` ANDs the attribute pairs, so the pair
# is the whole query. Only search is ever used: `secret-tool lookup` prints
# nothing but the secret, and search prints the secret too (below) — the
# difference is only which stream we allow ourselves to capture.
_SECRET_TOOL_PROBE_ARGV = [
    _SECRET_TOOL_BINARY,
    "search",
    "--all",
    "service",
    _KEYRING_SERVICE,
    "username",
    _KEYRING_USERNAME,
]

# How libsecret's secret-tool reports a hit (verified against tool/secret-tool.c
# in libsecret master): secret_tool_action_search() sets SECRET_SEARCH_LOAD_SECRETS
# unconditionally, and on_retrieve_secret() then writes the credential itself to
# STDOUT — g_print ("secret = ") followed by write_password_data()'s raw
# write (1, ...) — while the attributes go to STDERR as g_printerr
# ("attribute.%s = %s\n", key, value) lines. The search we run for its metadata
# therefore does load the credential into the CLI's own process memory, so stdout
# is closed (DEVNULL) and only the stderr markers are read, derived from the same
# constants as the argv so they cannot drift.
#
# The markers are taken with their trailing newline: g_printerr appends exactly
# "\n" per line, and an unanchored b"attribute.service = gemini" would also be
# satisfied by a hypothetical b"attribute.service = gemini-cli". Anchored, the
# verdict depends only on the exact pair the argv already AND-queries.
_SECRET_TOOL_HIT_MARKERS = (
    b"attribute.service = " + _KEYRING_SERVICE.encode() + b"\n",
    b"attribute.username = " + _KEYRING_USERNAME.encode() + b"\n",
)

# Cascade of interpreters for the scripted fallback. The absolute system entries
# come FIRST because they are the ones carrying the distro's secretstorage
# packages (reporter's field observation, same issue #1 comment); the bare
# "python3" entry is resolved through PATH, which on agent setups is typically
# the agent's own venv — the very interpreter that often lacks the package.
_KEYRING_PROBE_INTERPRETERS = ("/usr/bin/python3", "python3", "/usr/local/bin/python3")
# Generous, not measured against agy: the 1.2.x changelog strings in the binary
# mention longer keyring timeouts and a one-hour skip after a timeout, and a
# wedged D-Bus session can stall Secret Service activation for seconds.
_KEYRING_PROBE_TIMEOUT_SECONDS = 5.0

# Fallback for hosts without secret-tool: the same question asked through the
# secretstorage module instead of the CLI. The exact attribute pair (service
# gemini AND username antigravity, as verified live) is the match; the
# label-contains branch is documented cheap robustness: the go-keyring label
# embeds the username, so 'antigravity' in the label survives a service rename,
# while a gemini-cli credential never carries 'antigravity' in its label.
#
# Exit-code contract. Codes 1 and 2 are deliberately NOT reused: they are
# CPython's own conventions (1 = uncaught exception, which a broken or ancient
# interpreter raises before any of the try/except below runs; 2 = CLI misuse),
# so letting either mean "definitive miss" would let a broken interpreter
# masquerade as a searched-but-empty keyring and silently un-authenticate:
#   0 - an Antigravity credential exists
#   3 - the collections were readable and hold no Antigravity credential
#       (definitive miss: stop the interpreter cascade)
#   2 - this interpreter cannot answer at all (secretstorage not installed, no
#       D-Bus session bus, ...), so the cascade moves to the next one
# Anything else is treated like 2: cannot answer.
# It reads item attributes and the label only: get_secret() is never called.
_KEYRING_PROBE_SCRIPT = """\
import sys
try:
    import secretstorage
except Exception:
    sys.exit(2)

service = {service!r}
username = {username!r}
needle = {needle!r}


def label_matches(bus):
    # search_items() answers on attributes only, so walk every collection for
    # the go-keyring label form. A collection that cannot be read (locked,
    # broken) is skipped rather than aborting the whole label scan.
    for collection in secretstorage.get_all_collections(bus):
        try:
            for item in collection.get_all_items():
                if needle in (item.get_label() or "").lower():
                    return True
        except Exception:
            continue
    return False


try:
    bus = secretstorage.dbus_init()
    # search_items() matches server-side across ALL collections and never
    # creates a collection, unlike get_default_collection() which creates the
    # "Default" collection (and can fire a D-Bus unlock prompt) when the
    # default alias does not exist.
    hits = secretstorage.search_items(bus, {{"service": service, "username": username}})
    # search_items() returns a GENERATOR (secretstorage/collection.py), and a
    # generator object is always truthy — testing it directly would report
    # "found" on every host with a reachable keyring. Consume it:
    # next(hits, None) is not None asks "does at least one item exist", and
    # stops at the first hit instead of walking the whole keyring.
    if next(hits, None) is not None:
        sys.exit(0)
    if label_matches(bus):
        sys.exit(0)
    sys.exit(3)
except Exception:
    sys.exit(2)
""".format(service=_KEYRING_SERVICE, username=_KEYRING_USERNAME, needle=_KEYRING_USERNAME)


def _secret_tool_credential_present() -> bool | None:
    """Ask libsecret's CLI whether agy's credential item exists.

    Returns the verdict, or None when secret-tool could not answer at all —
    spawn failure of any kind, a timeout, or a non-zero rc (search returns 1 on
    a tool-level error, which is "couldn't answer", not "not found"). Only
    rc == 0 is a verdict; the caller then hands the question to the scripted
    probe, because a secret-tool failure is normally tool-specific (missing,
    broken, or wedged binary) rather than a verdict about the credential. A
    hung secret-tool (wedged session bus) must not read as "not authenticated".

    rc == 0 with no matching attribute lines is a definitive False: search
    exits 0 with empty stderr when nothing matched.
    """
    try:
        # Bytes, not text: secret-tool prints in the session locale, so nothing
        # is decoded. stdout is DEVNULL — it carries `secret = <credential>`
        # (see _SECRET_TOOL_HIT_MARKERS); only stderr, which holds the
        # `attribute.<name> = <value>` metadata, is captured.
        out = subprocess.run(
            list(_SECRET_TOOL_PROBE_ARGV),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=_KEYRING_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # missing tool, wedged D-Bus, TimeoutExpired
        return None
    if out.returncode != 0:
        return None
    stderr = out.stderr or b""
    return all(marker in stderr for marker in _SECRET_TOOL_HIT_MARKERS)


def _scripted_keyring_present() -> bool:
    """Ask secretstorage directly, cascading python3 interpreters.

    Exit code drives the cascade, using the script's pinned contract: 0 means
    the credential exists (stop, True), 3 means the collections were readable
    and hold no Antigravity credential (stop, False — definitive, another
    interpreter cannot answer better). Codes 1 and 2 are CPython's own
    conventions (uncaught exception, CLI misuse) and must never read as a miss,
    so a broken interpreter is "cannot answer" here, not a verdict; the same
    holds for a spawn failure or a timeout. All exhausted means False. stdout
    and stderr stay silenced: only the exit code is read.
    """
    seen: set[str] = set()
    for interpreter in _KEYRING_PROBE_INTERPRETERS:
        command = _existing_interpreter(interpreter)
        if command is None:
            continue
        # Dedupe on the real path, not the spelling: which() can hand back a
        # relative entry (an empty or "." PATH component joins to a bare name),
        # and a symlinked interpreter can land on the same file as an absolute
        # cascade entry. Either way the same interpreter must not be spawned —
        # and timed out — twice.
        identity = os.path.realpath(command)
        if identity in seen:
            continue
        seen.add(identity)
        try:
            proc = subprocess.run(
                [command, "-c", _KEYRING_PROBE_SCRIPT],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_KEYRING_PROBE_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):  # no such interpreter, TimeoutExpired
            continue
        if proc.returncode == 3:
            return False
        if proc.returncode == 0:
            return True
        # Anything else (CPython's own 1/2, our 2, or a code we do not know):
        # this interpreter cannot answer, try the next one.
    return False


def _existing_interpreter(interpreter: str) -> str | None:
    """Resolve one cascade entry to a runnable interpreter, or None if absent."""
    if "/" in interpreter:
        return interpreter if os.access(interpreter, os.X_OK) else None
    found = shutil.which(interpreter)
    # A PATH entry of "" or "." makes which() return a RELATIVE path, and
    # spawning that verbatim would execute <cwd>/python3 — an arbitrary local
    # file. Only absolute results are trustworthy; the absolute cascade entries
    # already cover hosts whose python3 is not on PATH at all.
    return found if found and os.path.isabs(found) else None


def _linux_keyring_present() -> bool:
    """True if agy's freedesktop Secret Service credential exists.

    On Linux agy keeps its session in the Secret Service (stored through
    zalando/go-keyring with service ``gemini`` and username ``antigravity``,
    per the reporter's sanitized live dump in issue #1, 2026-09-26) instead of
    an oauth token file — but only when a D-Bus session bus exists. Headless
    machines and containers make agy skip the keyring and fall back to the
    token file, so a missing bus means there is no keyring to look at and this
    degrades to False; the file scan in resolve_real_token_path() already
    covers those users.

    Zero-Exfiltration compliance, scoped to THIS plugin process: the credential
    is never received, parsed, logged, or transmitted here. secret-tool loads it
    into its OWN process memory — libsecret's search sets
    SECRET_SEARCH_LOAD_SECRETS and it prints the secret to stdout (see
    _SECRET_TOOL_HIT_MARKERS) — so we close that stream and read only the stderr
    attribute lines. The scripted fallback reads item attributes and labels and
    never calls get_secret().

    Asymmetry worth knowing: with secret-tool present its rc-0 exact-pair
    verdict STANDS, and there is no fall-through to the more permissive scripted
    check — the label insurance described next only ever applies on the
    scripted path.

    The scripted fallback is deliberately MORE permissive than the CLI probe
    (exact attribute pair OR label-contains), so an agy service rename is still
    caught on hosts where secret-tool is absent and its attribute search would
    miss. Documented trade-off: any non-agy credential whose label embeds
    "antigravity" matches the label branch and errs True.

    Cost, uncached (PR #2 adjudication): is_authenticated() runs per completion
    request, and one probe is marginal next to the agy child spawn this plugin
    also runs. Ceiling is ~20 s in the worst case (secret-tool 5 s, then up to
    3 interpreters x 5 s) and milliseconds typically. No caching: a positive
    TTL would outlive a logout and a negative one would block a fresh login.
    """
    if shutil.which(_SECRET_TOOL_BINARY) is not None:
        verdict = _secret_tool_credential_present()
        if verdict is not None:
            return verdict
    return _scripted_keyring_present()


# macOS: go-keyring's darwin backend shells out to /usr/bin/security and stores
# a generic password with service "gemini" and account "antigravity" in the
# login keychain (verified live against agy 1.2.11: `security
# find-generic-password -s gemini -a antigravity` finds exactly that item, and
# agy's cli.log reports "authenticated via keyring"). The absolute path is used
# so a PATH entry cannot shadow the system binary.
_SECURITY_BINARY = "/usr/bin/security"
# Without -g or -w, find-generic-password prints only the item's attributes (to
# stdout) and never the secret, so the probe never asks the keychain for the
# credential and never triggers an access prompt.
_SECURITY_PROBE_ARGV = [
    _SECURITY_BINARY,
    "find-generic-password",
    "-s",
    _KEYRING_SERVICE,
    "-a",
    _KEYRING_USERNAME,
]
# The -s/-a filters already select the exact pair; the markers re-check it so
# the verdict never rests on the return code alone. Each is anchored on the
# closing quote, so a hypothetical service "gemini-cli" does not match.
_SECURITY_HIT_MARKERS = (
    b'"svce"<blob>="' + _KEYRING_SERVICE.encode() + b'"',
    b'"acct"<blob>="' + _KEYRING_USERNAME.encode() + b'"',
)


def _macos_keychain_present() -> bool:
    """True if agy's macOS keychain item exists.

    Zero-Exfiltration compliance: only item attributes are requested (no -g/-w),
    so the credential never leaves the keychain. Fails closed like the Windows
    probe: a missing binary, a timeout, or any non-zero rc (44 is "item not
    found") reads as not authenticated. Uncached for the same reason as the
    Linux probe: a cached verdict would outlive a logout or block a fresh login.
    """
    try:
        out = subprocess.run(
            list(_SECURITY_PROBE_ARGV),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_KEYRING_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # missing binary, TimeoutExpired
        return False
    if out.returncode != 0:
        return False
    stdout = out.stdout or b""
    return all(marker in stdout for marker in _SECURITY_HIT_MARKERS)


def is_authenticated() -> bool:
    """Verify that the user has an active Antigravity OAuth session.

    Zero-Exfiltration compliance: We only verify file presence and non-zero
    size, or credential existence in the OS keyring. We NEVER read, parse, or
    transmit the token contents.
    """
    token_path = resolve_real_token_path()
    if not token_path:
        # An explicit ANTIGRAVITY_CONFIG_DIR still wins (see resolve_real_token_path).
        explicit_dir = os.getenv("ANTIGRAVITY_CONFIG_DIR", "").strip()
        if os.name == "nt" and not explicit_dir:
            return _windows_credential_present()
        # sys.platform is the right discriminator here, while the nt branch above
        # keeps os.name: "nt" is unambiguous, but os.name's "posix" means both
        # Linux and macOS, and only Linux exposes the freedesktop Secret Service
        # this probe reads.
        if sys.platform.startswith("linux") and not explicit_dir:
            return _linux_keyring_present()
        if sys.platform == "darwin" and not explicit_dir:
            return _macos_keychain_present()
        return False
    try:
        return token_path.is_file() and token_path.stat().st_size > 10
    except OSError:
        return False


def reap_orphaned_plugin_workers() -> int:
    """Kill agy workers whose isolated home was already deleted.

    A Hermes process that dies without close() leaves its agy worker
    orphaned (PPID=1) holding a conversation open on the shared account;
    its stream turns then tangle with every NEW session's turns (observed
    2026-11-11). The owning client's TemporaryDirectory is removed on
    clean close, so a worker whose HOME points into a nonexistent
    ``hermes_agy_*`` directory has no owner left. Scoped hard: the
    cmdline must carry the plugin's stream-json signature AND the env
    HOME must sit inside a deleted hermes_agy_* tempdir — the user's own
    interactive agy (HOME=/root) and other sessions' live workers are
    never touched. Linux-only (/proc); returns the number reaped.
    """
    if not sys.platform.startswith("linux"):
        return 0
    reaped = 0
    try:
        entries = os.listdir("/proc")
    except OSError:
        return 0
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(
                errors="replace"
            ).replace("\x00", " ")
            if "--input-format stream-json" not in cmdline or (
                "--disable-slash-commands" not in cmdline
            ):
                continue
            env_home = ""
            with open(f"/proc/{pid}/environ", "rb") as env_file:
                for pair in env_file.read().decode(errors="replace").split("\x00"):
                    if pair.startswith("HOME="):
                        env_home = pair[5:]
                        break
        except (OSError, PermissionError):
            continue
        marker = "/hermes_agy_"
        home_index = env_home.find(marker)
        if home_index == -1:
            continue
        if os.path.isdir(env_home):
            continue  # owning client still alive
        logger.warning(
            "Reaping orphaned agy worker pid=%d (owner tempdir %s is gone).",
            pid,
            env_home,
        )
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue
        reaped += 1
    return reaped


def setup_isolated_home(
    cwd: Path | str,
    config_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Create isolated HOME inside cwd and link authentic oauth token."""
    isolated_home = Path(cwd) / "home"
    isolated_gemini_dir = isolated_home / ".gemini" / "antigravity-cli"
    isolated_gemini_dir.mkdir(parents=True, exist_ok=True)

    real_token = (
        resolve_real_token_path(config_dir=config_dir)
        if config_dir is not None
        else resolve_real_token_path()
    )
    if real_token and _is_existing_file(real_token):
        # Reused cwd: a previous run may have selected the OTHER known
        # basename (e.g. a pre-upgrade agy1.1 run linked
        # antigravity-oauth-token). Such a leftover link would linger next
        # to the fresh one, so drop it — but only if it is a symlink we
        # created; never unlink a real file that could be user data.
        for stale_name in _TOKEN_FILENAMES:
            if stale_name == real_token.name:
                continue
            stale_link = isolated_gemini_dir / stale_name
            if os.path.islink(stale_link):
                with contextlib.suppress(OSError):
                    stale_link.unlink()
        # Preserve the selected basename so the agy1.2 filename keeps
        # working inside the isolated home (zero secret parsing).
        isolated_token = isolated_gemini_dir / real_token.name
        # Reused cwd: the link under the selected basename may itself be a
        # leftover pointing at a previous run's source. If that source is
        # stale but still present, the exists() guard below would skip
        # recreation and the child would use the old token; if it is
        # dangling (previous run's temp source deleted), symlink raises
        # FileExistsError and the copy2 fallback opens through the dangling
        # link and fails, leaving no usable token. Always relink to the
        # CURRENT real token. A real regular file is left untouched: it can
        # be a valid copy2 hardlink-failure artifact and could be user data.
        # Never unlink the resolved source itself, though: when
        # ANTIGRAVITY_CONFIG_DIR points at this very gemini dir, real_token
        # IS isolated_token, and unlinking it would relink the token to
        # itself — a self-referential symlink, ELOOP on open. Compare
        # resolved paths rather than raw ones: resolve_real_token_path()
        # echoes ANTIGRAVITY_CONFIG_DIR verbatim and cwd is caller-supplied,
        # so either side can be relative, and symlinked parents would make
        # one file alias two spellings past a raw comparison.
        is_resolved_source = isolated_token.resolve() == real_token.resolve()
        if not is_resolved_source and os.path.islink(isolated_token):
            with contextlib.suppress(OSError):
                isolated_token.unlink()
        if not isolated_token.exists():
            try:
                os.symlink(real_token, isolated_token)
            except OSError:
                try:
                    os.link(real_token, isolated_token)
                except OSError:
                    with contextlib.suppress(OSError):
                        shutil.copy2(real_token, isolated_token)

    _link_macos_keychains(isolated_home, config_dir=config_dir)
    return isolated_home, isolated_gemini_dir


def _link_macos_keychains(
    isolated_home: Path,
    config_dir: str | Path | None = None,
) -> None:
    """Expose the user's keychains inside the isolated HOME on macOS.

    agy 1.2 on macOS keeps its session in the login keychain (see
    _macos_keychain_present), and the keychain search list is resolved through
    $HOME/Library/Keychains. Under the isolated HOME that directory does not
    exist, so the child agy finds no credential and answers "Authentication
    required" even though the user is logged in (verified live, agy 1.2.11).
    Linking the directory restores exactly the access agy has when run
    normally; the isolation this HOME provides is for project files, not for
    agy's own credential. Skipped when ANTIGRAVITY_CONFIG_DIR is set, so an
    explicit token directory is not overridden by the keychain session (agy
    tries the keychain first).
    """
    if (
        sys.platform != "darwin"
        or (config_dir is not None and str(config_dir).strip())
        or os.getenv("ANTIGRAVITY_CONFIG_DIR", "").strip()
    ):
        return
    real_keychains = Path.home() / "Library" / "Keychains"
    if not real_keychains.is_dir():
        return
    isolated_keychains = Path(isolated_home) / "Library" / "Keychains"
    # Same directory already (isolated_home is, or links to, the real HOME).
    with contextlib.suppress(OSError):
        if isolated_keychains.resolve() == real_keychains.resolve():
            return
    if os.path.islink(isolated_keychains):
        # Reused cwd: a leftover link from a previous run may point elsewhere.
        with contextlib.suppress(OSError):
            isolated_keychains.unlink()
    elif isolated_keychains.exists():
        return  # a real directory: never replace it
    with contextlib.suppress(OSError):
        isolated_keychains.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(real_keychains, isolated_keychains, target_is_directory=True)


# Names that look like credentials. Hermes itself runs with gateway and dashboard secrets in its
# environment (SLACK_BOT_TOKEN, TELEGRAM_BOT_TOKEN, *_API_KEY, ...); agy is a closed-source binary and
# has no use for any of them, so they are removed from the child environment by default.
#
# This is a NAME heuristic. It also covers names whose value is a secret by convention (webhook URLs,
# DSNs, cookies, database and broker URLs), but it cannot know what an arbitrarily named variable
# holds. ``ANTIGRAVITY_ENV_STRICT`` (allow-list mode) is the reliable way to guarantee what agy sees.
_SECRET_NAME_RE = re.compile(
    r"(^|_)(TOKENS?|SECRETS?|PASSWORD|PASSWD|PASSPHRASE|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIALS?|AUTH|"
    r"WEBHOOKS?|DSN|COOKIES?)($|_)"
    r"|(^|_)(DATABASE|DB|REDIS|MONGO\w*|POSTGRES\w*|MYSQL|AMQP|BROKER|CACHE)_(URL|URI)($|_)",
    re.IGNORECASE,
)
# Names that match the pattern but are not Hermes secrets and that agy or git over ssh may need.
# (Bare SESSION is deliberately not in the pattern: DBUS_SESSION_BUS_ADDRESS is how agy reaches the
# Linux keyring for its own sign-in.)
_SECRET_NAME_ALLOW = frozenset({"SSH_AUTH_SOCK", "GPG_AGENT_INFO"})
_STRICT_VALUES = frozenset({"1", "true", "yes", "on"})
_STRICT_BASELINE = frozenset({
    "PATH", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "TMPDIR", "TEMP", "TMP",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "SSH_AUTH_SOCK",
    # Linux keyring sign-in (agy stores its session in the freedesktop Secret Service over D-Bus)
    "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
    # Windows needs these to start a process at all
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    "AGY_CLI_DISABLE_AUTO_UPDATE", "AGY_CLI_MODEL_API_MAX_RETRIES",
})


def _norm(name: str) -> str:
    """Environment names are case-insensitive on Windows."""
    return name.upper() if os.name == "nt" else name


def _env_names(var: str) -> set[str]:
    return {_norm(n.strip()) for n in os.environ.get(var, "").split(",") if n.strip()}


def _filtered_parent_env() -> dict[str, str]:
    """Parent environment minus anything that looks like a credential.

    ``ANTIGRAVITY_ENV_PASSTHROUGH`` (comma separated names) keeps specific variables that the
    pattern would drop. ``ANTIGRAVITY_ENV_STRICT`` (1, true, yes or on) goes further and passes
    only the variables named in ``ANTIGRAVITY_ENV_ALLOWLIST`` plus a minimal baseline (PATH,
    locale, temp dirs, TERM, TZ, proxy and certificate variables, keyring and Windows basics).
    """
    keep = _env_names("ANTIGRAVITY_ENV_PASSTHROUGH")
    if os.environ.get("ANTIGRAVITY_ENV_STRICT", "").strip().lower() in _STRICT_VALUES:
        allowed = {_norm(n) for n in _STRICT_BASELINE} | _env_names("ANTIGRAVITY_ENV_ALLOWLIST") | keep
        return {
            k: v
            for k, v in os.environ.items()
            if _norm(k) in allowed or k.upper().startswith("LC_")
        }
    safe = {_norm(n) for n in _SECRET_NAME_ALLOW}
    return {
        k: v
        for k, v in os.environ.items()
        if _norm(k) in keep or _norm(k) in safe or not _SECRET_NAME_RE.search(k)
    }


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def apply_proxy_env(env: dict[str, str], proxy: str | None) -> None:
    """Route agy's outbound HTTP(S) through an explicit proxy. No-op when unset."""
    proxy = (proxy or "").strip()
    if not proxy:
        return
    # agy (Go) reads only the HTTP(S) pair; ALL_PROXY is set too so tools agy
    # spawns (curl, git, pip) don't fall back to an inherited, different proxy.
    for key in (
        "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
        "ALL_PROXY", "all_proxy",
    ):
        env[key] = proxy
    # agy talks to its own local language server over loopback; that must never
    # be routed through the proxy.
    # Merge both casings: a parent may export NO_PROXY and no_proxy with
    # different entries. Dedup case-insensitively, keeping first spelling.
    raw = ",".join(filter(None, (env.get("NO_PROXY"), env.get("no_proxy"))))
    entries: dict[str, str] = {}
    for entry in (*raw.split(","), *_LOOPBACK_HOSTS):
        entry = entry.strip()
        if entry:
            entries.setdefault(entry.casefold(), entry)
    env["NO_PROXY"] = env["no_proxy"] = ",".join(entries.values())


def build_child_env(
    isolated_home: Path | str,
    config_dir: str | Path | None = None,
) -> dict[str, str]:
    """Construct child environment isolating home and session storage on POSIX and Windows.

    Credential-looking variables from the parent (Hermes) environment are not passed to agy.
    """
    env = _filtered_parent_env()
    home_str = str(isolated_home)
    env["HOME"] = home_str
    # Windows: Go's os.UserHomeDir() reads USERPROFILE then HOMEDRIVE+HOMEPATH
    env["USERPROFILE"] = home_str
    if "HOMEPATH" in env:
        env["HOMEPATH"] = home_str
    # agy's background updater (`agy --bg-updater`) opens its own console on
    # Windows even when agy itself is hidden. An explicit parent value wins.
    env.setdefault("AGY_CLI_DISABLE_AUTO_UPDATE", "true")

    # agy 1.2.16 detects SSH sessions via SSH_CONNECTION, SSH_CLIENT, or SSH_TTY
    # and forces file-based token storage ("Using file-based token storage because
    # SSH session detected"). When credentials live in the OS keyring and no real
    # token file exists, strip these variables so agy falls back to keyring auth.
    # Preserve SSH_AUTH_SOCK so agy tools can still use ssh-agent for git over SSH.
    # See soyelmismo/hermes-antigravity-subscription#18.
    if os.name != "nt":
        token_path = (
            resolve_real_token_path(config_dir=config_dir)
            if config_dir is not None
            else resolve_real_token_path()
        )
        if token_path is None:
            for var in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
                env.pop(var, None)

    apply_proxy_env(env, os.getenv("ANTIGRAVITY_PROXY"))
    return env


def _check_early_quota_error(
    gemini_dir: Path | str | None,
    min_mtime: float | None = None,
) -> str | None:
    """Check isolated agy logs for early RESOURCE_EXHAUSTED / 429 quota exhaustion.

    agy retries 429s internally without emitting anything to stdout: 8 attempts
    with exponential backoff (~140s) before 1.5.10, up to ~4 minutes since.
    Detecting this early allows fast failover.

    ``min_mtime`` is wall-clock epoch seconds (``time.time()``), the same clock
    as ``st_mtime``. Callers must not pass ``time.monotonic()``: it is not an
    epoch timestamp, so the comparison would treat every log as current.
    """
    if not gemini_dir:
        return None
    log_dir = Path(gemini_dir) / "log"
    if not log_dir.is_dir():
        return None

    try:
        log_files = sorted(
            log_dir.glob("cli-*.log"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not log_files:
            return None

        latest_log = log_files[0]
        if min_mtime is not None:
            # Allow 2.0s margin for filesystem timestamp resolution
            if latest_log.stat().st_mtime < (min_mtime - 2.0):
                return None

        with open(latest_log, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 16384))
            content = f.read()

        for line in reversed(content.splitlines()):
            lower_line = line.lower()
            if (
                "ai credits balance is too low" in lower_line
                or "credits balance is too low" in lower_line
                or "daily or billing cap" in lower_line
                or "spend cap exceeded" in lower_line
                or "spend cap reached" in lower_line
                or "prepaid balance" in lower_line
            ):
                return line.strip()
            # agy retries transient 429s itself (up to ~4 minutes since 1.5.10),
            # so a bare RESOURCE_EXHAUSTED/code 429 is not evidence the turn is
            # dead. Only a non-retryable quota or billing verdict ends the turn.
            if "RESOURCE_EXHAUSTED" in line and (
                "individual quota reached" in lower_line
                or "quota exceeded" in lower_line
                or "spend cap" in lower_line
                or "prepaid" in lower_line
                or "weekly limit" in lower_line
            ):
                start = line.find("RESOURCE_EXHAUSTED")
                if start != -1:
                    detail = line[start:]
                    retrying_idx = detail.rfind("), retrying in")
                    if retrying_idx != -1:
                        detail = detail[:retrying_idx]
                    if detail.count("(") < detail.count(")"):
                        detail = detail.rstrip(")")
                    return detail.strip()
                return line.strip()
    except Exception:
        pass
    return None

