"""Check selection only. Do not let the entry point open a station."""
from unittest.mock import patch
from harness.__main__ import main
from harness.decisions import DecisionSession, DecisionEpisode
from simulation.session import SimSession, SimEpisode


def test_real_defaults_to_read_only(monkeypatch):
    monkeypatch.delenv("ALLOW_MOTION", raising=False)
    with patch("harness.session.station_main", return_value=0) as launch:
        assert main(["real"]) == 0
        assert not launch.call_args.kwargs["live"]
        monkeypatch.setenv("ALLOW_MOTION", "1")
        main(["real", "--check"])
        assert not launch.call_args.kwargs["live"]
        main(["real"])
        assert launch.call_args.kwargs["live"]


def test_same_tool_contract():
    from harness.runtime.card import system_prompt
    from harness.session import ROOT
    session = object.__new__(DecisionSession)
    session.structured = object()
    session.task_skill, session.keep_held = "peg_in_hole", False
    device = SimSession(dict(engine="jaka-pick", seed=1), "test")
    device.structured = object()
    assert session.tools() == device.tools()
    assert system_prompt(session.prompt_folder()) == system_prompt(device.prompt_folder())
    assert system_prompt(session.prompt_folder()).strip() == (ROOT / "skills/peg_in_hole/SKILL.md").read_text().strip()
    assert DecisionEpisode._answer_inner is SimEpisode._answer_inner
