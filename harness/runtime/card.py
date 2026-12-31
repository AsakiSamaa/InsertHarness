"""Load ordered task prompt sections with optional per-file variants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "skills" / "prompts"


def system_prompt(bench: str, variant: str | None = None) -> str:
    if bench == "jaka_structured":
        text = (ROOT / "skills/peg_in_hole/SKILL.md").read_text(encoding="utf-8").strip()
        if variant == "without_verify_bottom":
            text = "\n".join(line for line in text.splitlines() if not line.startswith("- `verify_bottom("))
        return text + "\n"
    folder = PROMPTS / bench
    parts = [p for p in sorted(folder.glob("*.md")) if "." not in p.stem]
    if not parts:
        raise FileNotFoundError(f"no prompt files in {folder}")
    if variant:
        parts = [folder / f"{p.stem}.{variant}.md" if (folder / f"{p.stem}.{variant}.md").exists() else p
                 for p in parts]
    return "\n\n".join(p.read_text(encoding="utf-8").strip() for p in parts) + "\n"
