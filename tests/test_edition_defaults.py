from domain.models import DigestContent, DigestItem
from domain.renderers import render_threads_posts
from entrypoints.research_contract import with_env_edition


def test_the_env_edition_fills_a_missing_edition(monkeypatch):
    monkeypatch.setenv("OMNISUMMARY_EDITION", "aws")
    assert with_env_edition(["digest", "2026-12-14"]) == ["digest", "2026-12-14", "--edition", "aws"]


def test_an_explicit_edition_wins_over_the_env(monkeypatch):
    monkeypatch.setenv("OMNISUMMARY_EDITION", "aws")
    assert with_env_edition(["digest", "--edition", "invest"]) == ["digest", "--edition", "invest"]
    assert with_env_edition(["digest", "--edition=invest"]) == ["digest", "--edition=invest"]


def test_the_env_edition_goes_before_a_separator(monkeypatch):
    # After `--` argparse reads every token as a positional, so an appended flag became part of the topic.
    monkeypatch.setenv("OMNISUMMARY_EDITION", "aws")
    assert with_env_edition(["--", "--edition topic"]) == ["--edition", "aws", "--", "--edition topic"]
    assert with_env_edition(["--json", "--", "-x"]) == ["--json", "--edition", "aws", "--", "-x"]


def test_no_env_edition_leaves_the_arguments(monkeypatch):
    monkeypatch.delenv("OMNISUMMARY_EDITION", raising=False)
    assert with_env_edition(["trends"]) == ["trends"]


def _content() -> DigestContent:
    item = DigestItem(title="새 콘솔", url="https://aws.amazon.com/x", body="본문.", source_tag="AWS What's New")
    return DigestContent(lead="리드.", items=[item])


def test_the_source_line_can_be_left_out():
    _, with_line = render_threads_posts(_content())
    _, without = render_threads_posts(_content(), source_line=False)
    assert with_line[0].startswith("새 콘솔 (AWS What's New)")
    assert without[0].startswith("새 콘솔\n") and "AWS What's New" not in without[0]


def test_the_aws_template_drops_the_source_line():
    from pathlib import Path

    from shared import Config

    template = Path(__file__).resolve().parent.parent / "config" / "aws-template.yaml"
    assert Config.from_yaml(str(template)).pipeline.threads_source_line is False
