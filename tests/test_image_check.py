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
