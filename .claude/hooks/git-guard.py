"""Hook PreToolUse sur Bash : refuse les commandes git interdites par CLAUDE.md.

Claude Code envoie l'appel d'outil en JSON sur l'entrée standard.
Code de sortie 2 : la commande est bloquée et le message (stderr) est renvoyé à l'agent.
"""
import json
import re
import shlex
import subprocess
import sys

PROTECTED = "main"


def current_branch() -> str:
    try:
        out = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def targets_protected(ref: str) -> bool:
    """Vrai si un argument de push désigne la branche protégée (main, x:main, refs/heads/main)."""
    dest = ref.split(":")[-1].lstrip("+")
    return dest in (PROTECTED, f"refs/heads/{PROTECTED}")


def check_segment(tokens: list[str], branch: str) -> str | None:
    """Analyse une commande simple ; renvoie la raison du blocage ou None."""
    if len(tokens) >= 3 and tokens[:3] == ["gh", "pr", "merge"]:
        return "seul l'humain fusionne les PR (gh pr merge interdit)"
    if not tokens or tokens[0] != "git":
        return None
    args = [t for t in tokens[1:] if t not in ("-C",)]
    sub = next((a for a in args if not a.startswith("-")), "")
    rest = args[args.index(sub) + 1:] if sub in args else []
    if sub == "push":
        if any(a in ("-f", "--force") or a.startswith("--force-with-lease") for a in rest):
            return "pas de push forcé"
        refs = [a for a in rest if not a.startswith("-")]
        if any(targets_protected(r) for r in refs[1:]):
            return f"pas de push vers {PROTECTED}, passer par une branche et une PR"
        if len(refs) <= 1 and branch == PROTECTED:
            return f"pas de push depuis {PROTECTED}, passer par une branche et une PR"
    if sub in ("merge", "rebase", "commit") and branch == PROTECTED:
        return f"pas de {sub} sur {PROTECTED} : créer une branche (feature/..., fix/...)"
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    command = payload.get("tool_input", {}).get("command", "")
    if not command:
        return 0
    branch = current_branch()
    for segment in re.split(r"&&|\|\||;|\n|\|", command):
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        # Un « git switch main » plus loin dans la chaîne change la branche courante.
        if tokens[:2] in (["git", "switch"], ["git", "checkout"]) and len(tokens) >= 3:
            branch = tokens[-1]
        reason = check_segment(tokens, branch)
        if reason:
            print(f"Bloqué par le hook git-guard : {reason}.", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
