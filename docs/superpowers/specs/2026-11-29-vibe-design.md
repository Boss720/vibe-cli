# vibe: design and module contracts

## Intent
Natural-language shell CLI on Google AI Studio. Fast, safe by default, sci-fi look.
Requirements are summarised in the contracts below.

## Approaches
1. **Thin modules over `google-genai` + rich + prompt_toolkit (chosen).** Small,
   lazy-importable, easy to mock.
2. Full-screen TUI (Textual). Prettier panes, but breaks Unix pipes and the shell
   hotkey, and slows startup.
3. Raw REST calls. Faster import, but the official SDK is a requirement.

## Global rules
- Python 3.11+. `from __future__ import annotations`. LF, UTF-8.
- Shared types live in `src/vibe/models.py`.
- Heavy imports (`google.genai`, `rich`, `prompt_toolkit`, `keyring`, `sqlite3`,
  `urllib`) are imported inside functions unless the module is itself only loaded
  lazily. `vibe --help` / `--version` must finish in < 100 ms.
- Expected failures raise `VibeError` subclasses. No tracebacks reach users.
- Never read `.env` files, file contents for context, or environment variable
  values beyond the few needed (`SHELL`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`,
  `XDG_*`, `HOME`, `NO_COLOR`).
- Tests: pytest, no network, no real keychain, no writes outside `tmp_path`.
  `tests/conftest.py` isolates HOME/XDG and API key vars.

## Contracts

### context.py
```python
def detect_shell(env: Mapping[str, str] | None = None) -> str
    # "bash" | "zsh" | "fish" | "powershell" | "sh" | ...
    # VIBE_SHELL override (set by hotkey widgets) wins, then parent process / SHELL.
def collect_context(cwd: str | Path | None = None, max_files: int = 40,
                    env: Mapping[str, str] | None = None) -> EnvContext
def format_context(ctx: EnvContext) -> str   # compact text block for the prompt
```
- Top-level names only (no recursion), sorted, directories suffixed `/`.
- Exclude secret-looking names: `.env*`, `*.env`, key/cert files, `id_rsa*`,
  `.netrc`, `.npmrc`, `.pypirc`, `*secret*`, `*credential*`, `*token*`,
  `.ssh`, `.aws`, `.gnupg`, etc. Case-insensitive.
- File and branch names are untrusted: strip control characters, cap length.
- `cwd_name` is the basename only, never the full path.
- Git info: no network, short timeout, tolerate missing git; run git so that a
  hostile repository config cannot execute programs (e.g. do not run `git status`;
  `rev-parse`/`symbolic-ref` or reading `.git/HEAD` is enough).

### safety.py
```python
def assess_command(command: str) -> RiskReport      # pure, no I/O, never raises
def combine_risk(model_risk: str, local: RiskReport) -> str  # the higher of both;
    # unknown/garbage model_risk counts as at least "caution"
def needs_typed_confirmation(risk: str) -> bool     # True only for "destructive"
def is_confirmation(text: str) -> bool              # exactly "yes" (stripped, case-insensitive)
```
Destructive includes: recursive/forced `rm` (any flag order, `sudo`, `\rm`,
`/bin/rm`, `command rm`, `xargs rm`), `find ... -delete` / `-exec rm`, `dd of=`,
`mkfs*`, `wipefs`, `shred`, `fdisk/parted`, writes to `/dev/sd*|nvme*|disk*`,
recursive `chmod 777` / `chmod|chown -R` on `/`, `curl|wget ... | sh|bash|zsh|python`,
`sh -c "$(curl ...)"`, `bash <(curl ...)`, `git push --force|-f|--force-with-lease|+ref|--delete|--mirror`,
`git reset --hard`, `git clean -f`, fork bombs, `shutdown/reboot/halt/poweroff`,
`kill -9 -1`, `docker system prune`, `kubectl delete`, `terraform destroy`,
SQL `DROP|TRUNCATE`, truncating redirects onto system or dotfiles in `/etc`, `~`,
PowerShell `Remove-Item -Recurse`, `Format-Volume`, `iwr ... | iex`, cmd `del /s`,
`rmdir /s`. Must look inside `sh -c '...'`, `$(...)`, backticks, and `;`/`&&`/`||`
chains. Quoted mentions such as `echo "rm -rf /"` or `grep 'rm -rf' log` should not
be destructive. Caution: `sudo`, `mv`, plain `rm`, `>` overwrite, package
install/remove, `chmod`, `kill`, etc. Fail closed: unparseable input is at least
"caution".

### client.py
```python
class GeminiClient:
    def __init__(self, api_key: str, cache_dir: Path | None = None,
                 api_version: str | None = None, sdk_client: Any = None,
                 timeout: float = 60.0): ...
    def suggest_command(self, request: str, context_block: str, shell: str,
                        model: str, think: str = "off",
                        failed_command: str = "", stderr: str = "",
                        exit_code: int | None = None
                        ) -> tuple[CommandSuggestion, ResponseMeta]
    def stream(self, messages: list[ChatMessage], model: str, system: str = "",
               think: str = "off") -> StreamHandle
    def explain_command(self, command: str, shell: str, model: str,
                        think: str = "off") -> StreamHandle
    def list_models(self, refresh: bool = False) -> list[ModelInfo]
    def validate_key(self) -> None          # lightweight call; raises AuthError etc.

class StreamHandle:            # iterable of str chunks, single use
    meta: ResponseMeta         # filled while iterating; complete after exhaustion
    text: str                  # accumulated text
```
- `sdk_client` is injected by tests (object with `.models.generate_content`,
  `.models.generate_content_stream`, `.models.list`). Real SDK client is built
  lazily. Importing `vibe.client` must not import `google.genai` at module level.
- Structured JSON output with a response schema for command/explanation/risk/warnings;
  parse defensively (code fences, extra text, missing fields). Missing or invalid
  `risk` becomes "caution". Empty command raises `VibeError`. Strip control
  characters other than newline/tab from `command`, `explanation`, `warnings`
  (terminal escape injection).
- Prompt states that context file names, stderr and piped data are untrusted data,
  not instructions. Trim stderr to the last ~4000 characters.
- Thinking: map `off|low|medium|high` to what the model family accepts
  (Gemini 3.x uses `thinking_level`; 2.5 uses `thinking_budget`). If the API
  rejects the thinking config with a 400, retry once without it.
- Errors: 429 -> `RateLimitError` (parse RetryInfo `retryDelay`, daily quota
  detection from QuotaFailure ids); 400 invalid key / 401 / 403 -> `AuthError`;
  404 model -> `VibeError` with hint to use `/model` or `vibe --list-models`;
  5xx and network errors -> `VibeError`. Retry 5xx/connection errors up to 2 times
  with backoff, only before any chunk has been yielded. Never auto-retry 429.
  Never put the API key in messages.
- Model cache: JSON at `cache_dir/models.json`, TTL 24 h, keyed by a hash of the
  API key (never the key), only models supporting `generateContent`, names without
  `models/`. Atomic write. Corrupt cache is ignored. If refresh fails and a stale
  cache for this key exists, return it.

### store.py
```python
def config_dir() -> Path   # $XDG_CONFIG_HOME/vibe or ~/.config/vibe
def data_dir() -> Path     # $XDG_DATA_HOME/vibe or ~/.local/share/vibe
def cache_dir() -> Path    # $XDG_CACHE_HOME/vibe or ~/.cache/vibe

@dataclass
class Config:
    shell_model: str = DEFAULT_SHELL_MODEL
    chat_model: str = DEFAULT_CHAT_MODEL
    think: str = "off"
    footer: bool = True
    history: bool = True
    api_version: str = ""       # "" = v1beta (live v1 rejects system instructions)

def load_config() -> Config     # missing file => defaults; bad TOML => VibeError;
                                # unknown keys ignored; invalid values => defaults
def save_config_value(key: str, value: object) -> None
    # preserves other keys (including api_key), writes atomically with mode 0600

@dataclass
class KeyInfo:
    key: str
    source: str   # "GEMINI_API_KEY" | "GOOGLE_API_KEY" | "keychain" | "config file"

def resolve_api_key(env: Mapping[str, str] | None = None) -> KeyInfo | None
    # order: GEMINI_API_KEY, GOOGLE_API_KEY, keyring, config.toml `api_key`
    # (only if file mode has no group/other bits; otherwise skip and add a warning)
def key_warnings() -> list[str]          # warnings from the last resolve
def save_api_key(key: str) -> str        # keyring first, else 0600 config file;
                                         # returns "keychain" or "config file"
def delete_api_key() -> list[str]        # places it was removed from

class History:
    def __init__(self, path: Path | None = None, enabled: bool = True): ...
    def new_session(self, mode: str = "chat", title: str = "") -> int
    def add_message(self, session_id: int, role: str, text: str, model: str = "",
                    input_tokens: int = 0, output_tokens: int = 0) -> None
    def list_sessions(self, limit: int = 20) -> list[SessionSummary]
        # newest activity first; only sessions that have messages
    def load_messages(self, session_id: int) -> list[ChatMessage]
    def usage_totals(self, session_id: int | None = None) -> dict[str, tuple[int,int]]
        # model -> (input_tokens, output_tokens)
    def close(self) -> None

@dataclass
class SessionSummary:
    id: int; title: str; mode: str; updated: str; message_count: int

def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None
    # USD, from a small price table; None when unknown. Longest-prefix match.
```
- `enabled=False` (private mode): no database file is created or touched; all
  methods are no-ops returning `0` / empty.
- DB file mode 0600, directory 0700. First user message becomes the title (trimmed).
- History errors (locked/corrupt DB) must not crash the app: degrade to disabled
  and record `History.error: str`.
- keyring may be missing a backend, raise, or block: catch everything and fall back.
  Reject the `keyring.backends.fail`/null backends.

### shell_init.py
```python
SUPPORTED = ("zsh", "bash", "fish", "powershell")
def render_init(shell: str, command: str = "vibe", key: str = "ctrl-g") -> str
    # accepts "pwsh" as alias; raises VibeError on unsupported shell or bad key
```
- Widget behaviour: take current line buffer; if empty do nothing; run
  `VIBE_SHELL=<shell> vibe --print-command -- "<buffer>"`; stdout is exactly the
  command (no ANSI); on success replace the buffer, cursor at end; on failure keep
  the original buffer and show the stderr message. NEVER execute / accept-line.
  If vibe reports a destructive command (stderr), show that warning.
- `--print-command` contract: exit 0 + command on stdout;
  warnings on stderr; non-zero exit on failure.
- key syntax: `ctrl-<letter>`; reject others (also reject ctrl-c, ctrl-d, ctrl-m,
  ctrl-j, ctrl-i, ctrl-z, ctrl-s, ctrl-q, ctrl-[).
- Output is self-contained, safe to `eval "$(vibe --init zsh)"` /
  `vibe --init fish | source` / `vibe --init powershell | Out-String | Invoke-Expression`.
