"""Packaged JAKA task cards."""
from pathlib import Path

TASK_SKILLS = {"peg_in_hole": "peg_in_hole.md", "insert_dimm": "insert_dimm.md"}


def load_task_skill(name):
    if not name:
        return ""
    return (Path(__file__).resolve().parents[1] / "skills/tasks" / TASK_SKILLS[name]).read_text()
