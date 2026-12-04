# ◢◤ vibe

Plain English to shell commands, error repair, Unix pipes and chat, powered by
Kado or Google AI Studio (Gemini).

![A vibe command card marked SAFE, showing a find command, a plain-English explanation, one warning, and the keys to run, edit, copy, explain or cancel](docs/images/shell-card.png)

## TL;DR (explain like I'm five)

- **You say what you want in normal words.** vibe writes the computer command for you.
- **Nothing happens until you say so.** Press `Enter` to run it, or `q` to walk away.
- **Scary commands get a red label.** To run one you have to type `yes`.
- **If a command breaks, press `f`** and vibe tries to fix it.
- **It can read things you pipe into it,** like an error log, and explain them.
- **No key needed with the installers.** They come with free Kado access built in.
  Installing from source needs your own Kado or Google AI Studio key.

![A vibe command card marked DESTRUCTIVE in red, flagged by the local safety guard, requiring a typed yes before running](docs/images/destructive.png)

## 30-second install

Download the installer for your system from the
[latest release](https://github.com/Boss720/vibe-cli/releases/latest). It
includes free Kado access, so you don't need an API key.

- **Windows:** Download [`install-vibe-windows.cmd`](https://github.com/Boss720/vibe-cli/releases/latest/download/install-vibe-windows.cmd)
  and double-click it. If Windows shows a security warning, choose **More info**
  and then **Run anyway**.
- **macOS:** Download [`install-vibe-macos.command`](https://github.com/Boss720/vibe-cli/releases/latest/download/install-vibe-macos.command),
  then run `sh ~/Downloads/install-vibe-macos.command` in Terminal.
- **Linux:** Download [`install-vibe-linux.sh`](https://github.com/Boss720/vibe-cli/releases/latest/download/install-vibe-linux.sh),
  then run `sh ~/Downloads/install-vibe-linux.sh`.

Then open a new terminal and try it:

```bash
vibe "find the 10 largest files modified this week"
```

The installers set up Vibe for your user account only, with no admin rights.
They install [uv](https://docs.astral.sh/uv/) if it's missing and need
internet access to fetch Python 3.12 and other dependencies.

### Install from source

```bash
uv tool install git+https://github.com/Boss720/vibe-cli@v0.2.0
vibe auth                  # paste a key from https://aistudio.google.com/apikey
```

Requires Python 3.11+. `pipx install git+https://github.com/Boss720/vibe-cli@v0.2.0`
works too. From a clone, use `uv tool install .` (add `-e` for development).
Source installs don't include the built-in Kado access. Use your own key as
described in [Authentication](#authentication).

If `vibe` is not found afterwards, run `uv tool update-shell` and open a new terminal.

## Using your own Kado key with the installers

Your own key always takes priority over the built-in access. The installer
checks these in order:

1. `KADO_API_KEY` in the installer's environment.
2. A private text file named `kado.key` next to the installer, containing only
   the key.
3. A `kado_key_file` already set in your Vibe configuration.
4. The built-in access.

The installer verifies your key and saves it in your private Vibe configuration
for future terminals. The built-in access is never written to your
configuration. If Kado rejects the built-in access during an interactive
install, the installer asks for your own key. Share the installer on its own
and keep any `kado.key` file private.

## Building the installers

From a source checkout, run this to generate the three installers in
`dist/installers/`:

```bash
python3 packaging/build_installers.py --embed-key-file /path/to/shared-kado.key
```

Leave out `--embed-key-file` to build installers without built-in access. The
build fails if the embedded key is readable in any output. The key is still
recoverable by someone determined, because it is used on each user's machine.
Use a shared key with spending limits that you can revoke. To rotate it,
rebuild and publish new installers.

## Authentication

Set `KADO_API_KEY` through your shell's secret manager to use Kado. You can also
store the key in a private file and set its path in `~/.config/vibe/config.toml`:

```toml
kado_key_file = "/path/to/kado-key"
```

Vibe prefers `KADO_API_KEY` when both sources are set. Run `vibe auth` to verify
the configured key and `vibe --list-models` to see available models. Vibe uses
the managed `kado` model by default. Use `-m`, `/model`, or the
`kado_shell_model` and `kado_chat_model` settings to select another model.
Managed Kado uses gateway reasoning defaults and can automatically search the web.

If you're migrating from NanoGPT, replace `nanogpt_key_file` with
`kado_key_file` pointing to your new key, or set `KADO_API_KEY` and remove the
old setting. A legacy `nanogpt_key_file` entry selects Kado and requires a
Kado credential.

Set `provider = "gemini"` in the config to use Google AI Studio even when a Kado
key is available. Set `provider = "kado"` to require a Kado key.

`vibe auth` hides your input, checks the key with one lightweight call, then saves
it to the OS keychain (or `~/.config/vibe/config.toml` with mode `0600` if no
keychain is available). `vibe auth --logout` removes it.

Lookup order: `GEMINI_API_KEY`, `GOOGLE_API_KEY`, keychain, config file. A config
file readable by other users is ignored.

## Hotkey: type English, press Ctrl+G

The line at your prompt is replaced with a command. It is never executed for you.

| Shell | Add this | Where |
|---|---|---|
| zsh | `eval "$(vibe --init zsh)"` | `~/.zshrc` |
| bash | `eval "$(vibe --init bash)"` | `~/.bashrc` |
| fish | `vibe --init fish \| source` | `~/.config/fish/config.fish` |
| PowerShell | `vibe --init powershell \| Out-String \| Invoke-Expression` | `$PROFILE` |

Another key: `vibe --init zsh --key ctrl-o`.

## Usage

### Shell cards

```bash
vibe "show which process is using port 8080"
vibe -x "delete all node_modules folders under here"
```

| Key | Action |
|---|---|
| `Enter` / `r` | Run, with live output |
| `e` | Edit inline (Enter saves, Alt+Enter adds a line) |
| `c` | Copy to clipboard |
| `?` | Explain every flag and pipe |
| `q` / `Esc` | Cancel |

If a command fails, press `f` to send the command, exit code and the end of its
stderr back for a repaired command.

Commands run in a child shell, so `cd` and `export` do not affect your session.
Use the hotkey for those.

### Pipes

```bash
cat stacktrace.log | vibe "why is this failing and how do I fix it?"
git diff --staged | vibe "write a concise conventional commit message"
git diff --staged | vibe "write a commit message" | xclip -selection clipboard
```

On a terminal you get rendered Markdown. When stdout is redirected you get plain
text only: no colour, spinner or footer. Very large input is trimmed in the middle.

### Chat

Run `vibe` with no arguments. `Enter` sends; `Alt+Enter` or a trailing `\` adds a line.
Start typing a previous prompt to see a history suggestion. Press `Tab` to fill
it in, then edit it or press `Enter` to send. In the slash-command menu, `Tab`
cycles through completions.

| Command | Does |
|---|---|
| `/model [name]`, `/model --refresh` | Switch model (fuzzy picker of models your key can use) |
| `/think off\|low\|medium\|high` | Thinking level |
| `/cmd <request>` | Open a shell card |
| `/copy`, `/copy code` | Copy the last reply or code block |
| `/clear` | New conversation |
| `/history` | Browse and resume chat sessions |
| `/usage` | Tokens and rough cost |
| `/help`, `/exit` | Help, quit |

### Options

| Flag | Meaning |
|---|---|
| `-x`, `--exec` | Force shell mode |
| `-a`, `--ask` | Answer a question instead of suggesting a command |
| `--print-command` | Print only the command |
| `-m`, `--model` | Model for this run |
| `--think LEVEL` | Thinking level for this run |
| `-q`, `--quiet` | No metadata footer |
| `--private`, `--no-history` | Save nothing locally |
| `--list-models [--refresh]` | Models available to your key (cached 24 h) |
| `--debug` | Show tracebacks |

Exit codes: `0` ok, `1` error, `2` usage, `3` auth, `75` rate limited,
`130` interrupted; after running a command, that command's exit code.

## Configuration

`~/.config/vibe/config.toml`

```toml
shell_model = "gemini-3.5-flash-lite"
chat_model  = "gemini-3.8-flash"
think       = "off"     # off | low | medium | high
footer      = true
history     = true
api_version = ""        # empty = v1beta
```

History lives in `~/.local/share/vibe/history.db`.

Gemini 3.x models cannot switch thinking off completely, so `off` requests the
lowest level the model family offers.

vibe uses API version `v1beta` by default: the live `v1` API rejects the system
instructions vibe relies on. Leave `api_version` empty unless you have a reason.

## Safety and privacy

- Nothing runs without a keypress. Type-ahead is discarded before each prompt.
- A local pattern guard rates every command independently of the model; the higher
  risk wins. Destructive commands need a typed `yes`.
- The guard is a safety net, not a sandbox. It cannot recognise every dangerous
  command (for example, a script that deletes files). Read before you run.
- Sent to the API: your request, OS, architecture, shell, current folder name,
  git branch, top-level file names (secret-looking names removed), anything you
  pipe in, and, if you ask for a fix, the end of the failed command's stderr.
- `.env` files and environment variable values are not collected. Piped data and
  stderr are sent as you provide them, so do not pipe secrets.
- Exchanges that include piped data are not saved to history, because replies can
  echo it. `--private` saves nothing, including model and thinking preferences.
- Free-tier AI Studio traffic may be used by Google to improve its products; see
  the [Gemini API terms](https://ai.google.dev/gemini-api/terms).

## Development

```bash
uv sync
uv run pytest
```
