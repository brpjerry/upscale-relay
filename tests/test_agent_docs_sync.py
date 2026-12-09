"""Ensure AGENTS.md and CLAUDE.md stay synchronized apart from their heading."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# Bugs caught: 0, False positives: 0
def test_agents_and_claude_md_stay_identical_after_heading():
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()
    assert agents[0].startswith("# AGENTS.md")
    assert claude[0].startswith("# CLAUDE.md")
    assert agents[1:] == claude[1:], "AGENTS.md and CLAUDE.md diverged; keep them identical apart from line 1"
