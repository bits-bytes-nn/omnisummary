import pytest

from entrypoints import image_check
from shared import Config


def test_a_clean_image_config_passes(capsys, monkeypatch):
    monkeypatch.delenv("OMNISUMMARY_EDITION", raising=False)
    image_check.main()
    assert "image OK: ai" in capsys.readouterr().out


def test_an_image_that_loaded_another_edition_fails_the_build(monkeypatch):
    monkeypatch.setenv("OMNISUMMARY_EDITION", "invest")
    monkeypatch.setattr(image_check.Config, "load", classmethod(lambda cls, edition=None: Config()))
    with pytest.raises(SystemExit, match="loaded edition '', expected 'invest'"):
        image_check.main()


def test_bare_code_defaults_fail_the_build(monkeypatch):
    monkeypatch.delenv("OMNISUMMARY_EDITION", raising=False)
    monkeypatch.setattr(image_check.Config, "load", classmethod(lambda cls, edition=None: Config()))
    with pytest.raises(SystemExit, match="bare code defaults"):
        image_check.main()


def test_an_edition_without_web_search_passes(capsys, monkeypatch):
    monkeypatch.setenv("OMNISUMMARY_EDITION", "weekly")
    edition = Config(
        edition="weekly",
        pipeline={"threads_footer": "footer", "domain_rules": "- rule"},
    )
    monkeypatch.setattr(image_check.Config, "load", classmethod(lambda cls, edition_name=None: edition))
    image_check.main()
    assert "image OK: weekly" in capsys.readouterr().out


def test_the_investing_template_keeps_its_disclaimer_footer():
    """The image check no longer demands a footer from every edition (the weekly AWS edition posts plain news
    without one), so the investing disclaimer is pinned here instead."""
    from pathlib import Path

    template = Path(__file__).resolve().parent.parent / "config" / "invest-template.yaml"
    assert Config.from_yaml(str(template)).pipeline.threads_footer.strip()


def test_all_checks_the_ai_edition_and_every_local_edition(capsys, monkeypatch):
    checked = []
    monkeypatch.setattr(image_check, "local_editions", lambda: ["invest", "aws"])
    monkeypatch.setattr(image_check, "check", lambda edition: checked.append(edition))
    monkeypatch.setattr(image_check.sys, "argv", ["image_check", "--all"])
    image_check.main()
    assert checked == ["", "invest", "aws"]


def test_local_editions_skip_the_ai_config_and_templates(tmp_path):
    from shared.config import local_editions

    for name in ("config", "config-template", "invest", "invest-template", "aws"):
        (tmp_path / f"{name}.yaml").write_text("")
    assert local_editions(tmp_path) == ["aws", "invest"]


def test_a_mascot_without_its_sheet_file_fails_the_build(monkeypatch):
    monkeypatch.delenv("OMNISUMMARY_EDITION", raising=False)
    config = Config.load()
    config.pipeline.visual_character_enabled = True
    config.pipeline.visual_character_reference = "assets/absent.jpg"
    monkeypatch.setattr(image_check.Config, "load", classmethod(lambda cls, edition=None: config))
    with pytest.raises(SystemExit, match="character reference sheet missing"):
        image_check.main()
    config.pipeline.enable_comic = False
    image_check.main()
