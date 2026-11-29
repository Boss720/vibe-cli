"""Hotkey widgets: turn the plain English on the prompt into a command.

Every widget replaces the line in place and never executes it. The request is
passed as a single argument and the output is only ever assigned to the edit
buffer, so neither is evaluated by the shell.
"""

from __future__ import annotations

import re

from vibe.models import VibeError

SUPPORTED = ("zsh", "bash", "fish", "powershell")

# Keys that carry terminal or line-editing meaning (interrupt, EOF, Tab, Enter,
# suspend, flow control).
_RESERVED = frozenset("cdmjizsq")

_ZSH = r"""# vibe hotkey for zsh: type English, press @LABEL@
_vibe_widget() {
  emulate -L zsh
  [[ -n "${BUFFER//[[:space:]]/}" ]] || return 0
  local output errfile message code
  errfile=$(command mktemp "${TMPDIR:-/tmp}/vibe.XXXXXX") || return 1
  zle -R "vibe: thinking…"
  {
    output=$(VIBE_SHELL=zsh command @CMD@ --print-command -- "$BUFFER" </dev/null 2>"$errfile")
    code=$?
    message=$(<"$errfile")
  } always {
    command rm -f -- "$errfile"
  }
  if (( code == 0 )) && [[ -n "$output" ]]; then
    BUFFER=$output
    CURSOR=${#BUFFER}
  fi
  zle reset-prompt
  [[ -z "$message" ]] || zle -M -- "$message"
}
zle -N _vibe_widget
bindkey '^@UPPER@' _vibe_widget
"""

_BASH = r"""# vibe hotkey for bash: type English, press @LABEL@
_vibe_widget() {
  [[ -n "${READLINE_LINE//[[:space:]]/}" ]] || return 0
  local output errfile code
  errfile=$(command mktemp "${TMPDIR:-/tmp}/vibe.XXXXXX") || return 1
  printf 'vibe: thinking…\n' >&2
  output=$(VIBE_SHELL=bash command @CMD@ --print-command -- "$READLINE_LINE" </dev/null 2>"$errfile")
  code=$?
  [[ ! -s "$errfile" ]] || command cat -- "$errfile" >&2
  command rm -f -- "$errfile"
  if (( code == 0 )) && [[ -n "$output" ]]; then
    READLINE_LINE=$output
    READLINE_POINT=${#READLINE_LINE}
  fi
}
if [[ $- == *i* ]]; then
  bind -x '"\C-@LETTER@": _vibe_widget'
fi
"""

_FISH = r"""# vibe hotkey for fish: type English, press @LABEL@
function _vibe_widget --description 'vibe: English to command'
    set -l request (commandline | string collect)
    string match -qr '\S' -- "$request"; or return 0
    set -l outfile (command mktemp); or return 1
    set -l errfile (command mktemp); or begin
        command rm -f -- $outfile
        return 1
    end
    printf '\nvibe: thinking…\n' >&2
    env VIBE_SHELL=fish @CMD@ --print-command -- "$request" </dev/null >$outfile 2>$errfile
    set -l code $status
    if test -s $errfile
        command cat -- $errfile >&2
    end
    if test $code -eq 0; and test -s $outfile
        set -l result (string collect <$outfile)
        commandline -r -- "$result"
        commandline -C (string length -- "$result")
    end
    command rm -f -- $outfile $errfile
    commandline -f repaint
end
bind \c@LETTER@ _vibe_widget
if bind -M insert >/dev/null 2>&1
    bind -M insert \c@LETTER@ _vibe_widget
end
"""

_POWERSHELL = r"""# vibe hotkey for PowerShell: type English, press @LABEL@
Set-PSReadLineKeyHandler -Chord 'Ctrl+@LETTER@' -BriefDescription 'vibe' -ScriptBlock {
    $line = $null
    $cursor = $null
    [Microsoft.PowerShell.PSConsoleReadLine]::GetBufferState([ref]$line, [ref]$cursor)
    if ([string]::IsNullOrWhiteSpace($line)) { return }
    $previousShell = $env:VIBE_SHELL
    $errorFile = [System.IO.Path]::GetTempFileName()
    try {
        $env:VIBE_SHELL = 'powershell'
        $result = (& @CMD@ --print-command -- $line 2>$errorFile) -join "`n"
        $code = $LASTEXITCODE
        $message = Get-Content -Raw -LiteralPath $errorFile
        # An Enter pressed while waiting must not run the new line.
        while ([Console]::KeyAvailable) { $null = [Console]::ReadKey($true) }
        if ($code -eq 0 -and $result) {
            [Microsoft.PowerShell.PSConsoleReadLine]::Replace(0, $line.Length, $result)
            [Microsoft.PowerShell.PSConsoleReadLine]::SetCursorPosition($result.Length)
        }
        if ($message) {
            [Console]::Error.WriteLine("`n$message")
            [Microsoft.PowerShell.PSConsoleReadLine]::InvokePrompt()
        }
    } finally {
        $env:VIBE_SHELL = $previousShell
        Remove-Item -LiteralPath $errorFile -ErrorAction SilentlyContinue
    }
}
"""

_TEMPLATES = {"zsh": _ZSH, "bash": _BASH, "fish": _FISH, "powershell": _POWERSHELL}


def render_init(shell: str, command: str = "vibe", key: str = "ctrl-g") -> str:
    """Return a self-contained snippet binding ``key`` for ``shell``."""
    name = shell.strip().lower()
    if name == "pwsh":
        name = "powershell"
    if name not in _TEMPLATES:
        raise VibeError(
            f"Unsupported shell '{shell}'.", f"Choose one of: {', '.join(SUPPORTED)}."
        )
    match = re.fullmatch(r"ctrl-([a-z])", key.strip().lower())
    if not match:
        raise VibeError(f"Invalid hotkey '{key}'.", "Use ctrl-<letter>, for example ctrl-g.")
    letter = match.group(1)
    if letter in _RESERVED:
        raise VibeError(f"ctrl-{letter} is reserved by the terminal.", "Pick another letter.")
    if not re.fullmatch(r"[A-Za-z0-9_./][A-Za-z0-9_./-]*", command):
        raise VibeError(f"Invalid command name '{command}'.")
    values = {"@CMD@": command, "@LETTER@": letter, "@UPPER@": letter.upper(),
              "@LABEL@": f"Ctrl+{letter.upper()}"}
    snippet = _TEMPLATES[name]
    for token, value in values.items():
        snippet = snippet.replace(token, value)
    return snippet
