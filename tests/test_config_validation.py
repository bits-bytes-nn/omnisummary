import re
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from adapters.collectors.base import degradation_reason
from shared.config import (
    AgentConfig,
    AWSConfig,
    CollectorsConfig,
    Config,
    ModelsConfig,
    PipelineConfig,
    RedditCollectorConfig,
    get_config,
)
from shared.constants import COLLECTOR_NAMES
from shared.models import (
    BUILTIN_MODELS,
    CLAUDE_OPUS_5_5,
    CLAUDE_SONNET_4_6,
    CLAUDE_SONNET_5_5,
    DEFAULT_MODEL,
    STAGE_DEFAULTS,
    ModelStage,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CONFIG_TEMPLATE = CONFIG_DIR / "config-template.yaml"

# EVERY config file in the repo, parametrized. config/config.yaml is gitignored, so a test that
# skipped without it asserted nothing in CI — the model-registry-sync and code-default-vs-deployed
# invariants only ever ran on one laptop. The tracked template is always present, so the assertion
# is never vacuous, and a developer's local config.yaml is checked on top of it.
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))
CONFIG_IDS = [p.name for p in CONFIG_FILES]


class TestStrictConfig:
    def test_unknown_key_rejected(self):
        # A typo'd config key must fail loudly (extra="forbid"), not be silently dropped and fall
        # back to a code default — critical for the delivery toggles.
        with pytest.raises(ValidationError):
            PipelineConfig(enable_thread_post=True)  # typo of enable_threads_post
        with pytest.raises(ValidationError):
            Config(pipeline={"min_scor": 0.5})  # typo of min_score

    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    def test_every_config_file_loads_under_strict_validation(self, config_path):
        # Every config file must contain only known keys (guards against a strict-mode regression
        # where a real key isn't modeled). Parametrized over the DIRECTORY, so the tracked template
        # always makes this non-vacuous: config.yaml is gitignored and the old skip meant CI checked
        # nothing at all.
        cfg = Config.from_yaml(str(config_path))
        assert cfg.pipeline.top_n >= 1
        assert cfg.aws.project_name

    def test_config_template_ships_no_live_sources(self):
        # Placeholder-only lists: a template must not silently start collecting from somewhere,
        # and the code defaults must not fill them in either.
        cfg = Config.from_yaml(str(CONFIG_TEMPLATE))
        assert cfg.collectors.rss.feeds == []
        assert cfg.collectors.reddit.subreddits == []
        assert cfg.collectors.youtube.channels == []
        assert cfg.collectors.rsshub.accounts == []

    def test_reddit_subreddits_default_is_empty(self):
        # A live source list must come from config.yaml, never from a code default (which would
        # keep collecting if the config key were ever dropped or typo'd out).
        assert RedditCollectorConfig().subreddits == []

    def test_top_n_lower_bound(self):
        with pytest.raises(ValidationError):
            PipelineConfig(top_n=0)
        with pytest.raises(ValidationError):
            PipelineConfig(top_n=-3)


class TestGetConfigCache:
    def test_parses_the_yaml_once(self):
        # Config.load() re-reads and re-validates the whole YAML on every call; a single research
        # run did that dozens of times (once per tool invocation). get_config() must parse once.
        with patch.object(Config, "load", wraps=Config.load) as load:
            first = get_config()
            second = get_config()
        assert first is second
        assert load.call_count == 1

    def test_cache_clear_reloads(self):
        first = get_config()
        get_config.cache_clear()
        assert get_config() is not first


class TestModels:
    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    def test_every_config_file_resolves_each_stage_to_a_registered_model(self, config_path):
        models = Config.from_yaml(str(config_path)).models
        for stage in ModelStage:
            assert models.info(models.for_stage(stage)).max_output_tokens > 0

    def test_an_unlisted_stage_runs_on_its_code_default_or_the_default(self):
        models = ModelsConfig(default=CLAUDE_OPUS_5_5)
        assert models.for_stage(ModelStage.DIGEST) == CLAUDE_OPUS_5_5
        assert models.for_stage(ModelStage.TOKEN_COUNT) == CLAUDE_SONNET_4_6

    def test_a_stage_override_replaces_only_that_stage(self):
        models = ModelsConfig(stages={"ranking": CLAUDE_OPUS_5_5})
        assert models.for_stage(ModelStage.RANKING) == CLAUDE_OPUS_5_5
        assert models.for_stage(ModelStage.DIGEST) == DEFAULT_MODEL
        assert models.for_stage(ModelStage.RESEARCH) == STAGE_DEFAULTS[ModelStage.RESEARCH]
        assert models.for_stage(ModelStage.TOKEN_COUNT) == CLAUDE_SONNET_4_6

    @pytest.mark.parametrize(
        "section", [{"default": "anthropic.claude-unknown"}, {"stages": {"digest": "anthropic.claude-unknown"}}]
    )
    def test_an_unregistered_model_is_rejected_at_load(self, section):
        with pytest.raises(ValidationError, match="not registered"):
            ModelsConfig(**section)

    def test_an_unknown_stage_name_is_rejected_at_load(self):
        with pytest.raises(ValidationError):
            ModelsConfig(stages={"digset": CLAUDE_SONNET_5_5})

    def test_a_registry_entry_makes_a_new_model_selectable(self):
        models = ModelsConfig(
            stages={"digest": "anthropic.claude-new"},
            registry={"anthropic.claude-new": {"provider": "anthropic", "max_output_tokens": 32000, "effort": "high"}},
        )
        assert models.for_stage(ModelStage.DIGEST) == "anthropic.claude-new"
        assert models.info("anthropic.claude-new").effort == "high"

    def test_a_registry_entry_overrides_a_built_in(self):
        models = ModelsConfig(registry={CLAUDE_SONNET_5_5: {"provider": "anthropic", "max_output_tokens": 8000}})
        assert models.info(CLAUDE_SONNET_5_5).max_output_tokens == 8000
        assert BUILTIN_MODELS[CLAUDE_SONNET_5_5].max_output_tokens == 64000

    def test_a_registry_entry_must_state_its_provider(self):
        with pytest.raises(ValidationError, match="provider"):
            ModelsConfig(registry={"openai.gpt-new": {"max_output_tokens": 32000}})

    def test_the_token_counter_must_support_count_tokens(self):
        with pytest.raises(ValidationError, match="CountTokens"):
            ModelsConfig(stages={"token-count": CLAUDE_SONNET_5_5})

    @pytest.mark.parametrize(
        "template", sorted((Path(__file__).resolve().parent.parent / "config").glob("*-template.yaml")), ids=str
    )
    def test_every_stage_of_a_tracked_template_runs_on_a_priced_model(self, template):
        """An unpriced model's calls are logged as "unpriced" and the cost report undercounts them."""
        models = Config.from_yaml(str(template)).models
        unpriced = {
            stage.value: models.for_stage(stage)
            for stage in ModelStage
            if stage is not ModelStage.TOKEN_COUNT and models.info(models.for_stage(stage)).price is None
        }
        assert unpriced == {}

    def test_in_use_lists_each_model_with_its_stages(self):
        used = ModelsConfig(stages={"ranking": CLAUDE_OPUS_5_5}).in_use()
        assert ModelStage.RANKING in used[CLAUDE_OPUS_5_5]
        assert ModelStage.RESEARCH in used[STAGE_DEFAULTS[ModelStage.RESEARCH]]
        assert ModelStage.DIGEST in used[DEFAULT_MODEL]
        assert sum(len(stages) for stages in used.values()) == len(ModelStage)


class TestImageSizes:
    """image_sizes' keys are the VisualBrief orientation vocabulary, not free-form labels: the editor
    is offered the keys and the brief's orientation is looked up in the same dict. The old test just
    mirrored the code defaults, so a renamed key stayed green while every brief silently coerced to
    the default orientation."""

    def test_values_are_pixel_dimensions(self):
        assert all(re.fullmatch(r"\d+x\d+", size) for size in PipelineConfig().image_sizes.values())

    def test_sizes_are_overridable(self):
        cfg = PipelineConfig(
            image_sizes={"tall": "512x1536", "square": "512x512", "landscape": "768x512", "portrait": "512x768"}
        )
        assert cfg.image_sizes["portrait"] == "512x768"

    def test_a_renamed_or_missing_orientation_key_fails_load(self):
        with pytest.raises(ValidationError, match="orientation vocabulary"):
            PipelineConfig(image_sizes={"tall": "1024x1536", "wide": "1536x1024", "square": "1024x1024"})
        with pytest.raises(ValidationError, match="orientation vocabulary"):
            PipelineConfig(image_sizes={"square": "1024x1024", "landscape": "1536x1024"})

    def test_a_non_pixel_size_fails_load(self):
        with pytest.raises(ValidationError, match="1024x1536"):
            PipelineConfig(
                image_sizes={"square": "big", "landscape": "1536x1024", "portrait": "1024x1536"},
            )


class TestVisualImageQuality:
    """Unset, the tier was OpenAI's "auto" — which decides both the on-image text legibility and a
    ~4x per-image price swing, while the render log could only say `quality=auto->unreported`."""

    @pytest.mark.parametrize(
        "config_path",
        [p for p in CONFIG_FILES if p.stem.endswith("-template")],
        ids=[p.name for p in CONFIG_FILES if p.stem.endswith("-template")],
    )
    def test_every_template_pins_a_tier(self, config_path):
        assert Config.from_yaml(str(config_path)).pipeline.visual_image_quality

    def test_a_typo_fails_at_config_load(self):
        # Not as an OpenAI 400 inside the visual Lambda, hours later and only on the day it renders.
        with pytest.raises(ValidationError):
            PipelineConfig(visual_image_quality="hihg")

    def test_empty_stays_a_valid_explicit_opt_out(self):
        assert PipelineConfig(visual_image_quality="").visual_image_quality == ""


class TestSourceSlotVocabulary:
    """source_slots keys are matched against item.source_type.value in the ranker's guaranteed-slot
    pass. A typo'd key matches no item at all: the guarantee silently disappears and the fill pass
    falls back to DEFAULT_SOURCE_SLOT for that source."""

    def test_an_unknown_source_name_fails_load(self):
        with pytest.raises(ValidationError, match="unknown source type"):
            PipelineConfig(source_slots={"websearch": 2})  # the real value is 'web'

    def test_no_slots_at_all_is_allowed(self):
        # A legitimate config: no per-source guarantees (the origin cap still applies).
        assert PipelineConfig(source_slots={}).source_slots == {}


class TestAlertOnEmptyVocabulary:
    """alert_on_empty is matched against the health report's source names. A name that is not a
    collector alerts on NOTHING, so the dark source it was meant to watch just stays dark."""

    def test_an_unknown_collector_name_fails_load(self):
        with pytest.raises(ValidationError, match="unknown collector"):
            CollectorsConfig(alert_on_empty=["websearch"])  # the collector is named 'web_search'

    def test_the_vocabulary_matches_the_collector_registry(self):
        # The names must be exactly what the runner can actually build; otherwise a source could be
        # named here that never appears in a health report (or vice versa).
        from unittest.mock import MagicMock

        from entrypoints.bootstrap import collector_registry

        assert set(collector_registry(Config(), MagicMock())) == set(COLLECTOR_NAMES)


class TestCodeDefaultsMatchTheDeployedConfig:
    """A code default that disagrees with config.yaml is a live trap: it is what a deployment
    without a config.yaml (and every PipelineConfig() in a test) silently gets."""

    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    def test_delivery_toggles_are_explicit_in_every_config(self, config_path):
        # Delivery routing must come from the file, never a code default: the visual Lambda is the
        # only Threads publish path, and enable_threads_post defaults to False in code.
        import yaml

        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))["pipeline"]
        assert "enable_threads_post" in raw


class TestParkedSourceTripwires:
    """The two S3-parked sources (youtube, rsshub) are collected by a DAILY local sync cron, so
    park_max_age_hours has to be set in the file: the code default of 36 is MORE than one sync
    cadence, so a completely skipped sync day still read FRESH/OK — and with no RSSHub in AWS the
    park file is the only X path there is.

    The empty-rate tripwire is per source, and only rsshub arms it. It targets all-200-with-no-entries
    (expired X cookies making every account feed answer empty), which trips no failure rate at all.
    YouTube has no such shape: a revoked key, an exhausted quota and a datacenter-IP block all RAISE
    and already report FAILED, so arming it there only fired on days when every low-cadence channel
    was quiet — a normal day, and exactly the alert fatigue alert_on_empty's comment argues against.
    """

    # The local sync runs once a day, so a park file older than one cadence has missed a whole run.
    _ONE_SYNC_CADENCE_HOURS = 24
    _PARKED_SOURCES = ("youtube", "rsshub")

    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    def test_the_empty_rate_tripwire_is_armed_for_the_source_with_a_silent_outage(self, config_path):
        source = Config.from_yaml(str(config_path)).collectors.rsshub
        assert source.empty_rate_threshold is not None or not source.enabled

    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    def test_youtube_does_not_alert_on_a_quiet_day(self, config_path):
        # 9 weekly-cadence channels at max_videos_per_channel 1 all being quiet is 100% empty, which
        # any armed threshold reports as DEGRADED → an SNS 'Source Health' ALERT on a normal day.
        config = Config.from_yaml(str(config_path))
        assert config.collectors.youtube.empty_rate_threshold is None
        assert "youtube" not in config.collectors.alert_on_empty

    @pytest.mark.parametrize("config_path", CONFIG_FILES, ids=CONFIG_IDS)
    @pytest.mark.parametrize("source_name", _PARKED_SOURCES)
    def test_a_skipped_sync_day_cannot_read_fresh(self, config_path, source_name):
        source = getattr(Config.from_yaml(str(config_path)).collectors, source_name)
        assert source.park_max_age_hours <= self._ONE_SYNC_CADENCE_HOURS or not source.enabled

    def test_an_armed_threshold_reports_an_all_empty_source(self):
        reason = degradation_reason(
            total=10,
            failed=0,
            empty=10,
            what="account feeds",
            threshold=50.0,
            empty_threshold=90.0,
        )
        assert "returned nothing" in reason


class TestLoadNeverSilentlyShipsAnEmptyConfig:
    """`if not config_path.exists(): return cls()` was silent and wrong.

    config/config.yaml is gitignored and the Dockerfile COPYs config/, so a clean-checkout image —
    which is exactly what CI builds and validates — resolved to bare code defaults: empty
    rss/reddit/youtube lists and region us-east-1. Nothing raised; the first sign was a digest with
    no stories."""

    def test_a_deployed_lambda_never_falls_back_to_the_template(self, tmp_path, monkeypatch):
        # The template's placeholder sources would collect almost nothing and still publish.
        monkeypatch.setattr("shared.config.Path", _ConfigDirRedirect(tmp_path, keep=("config-template.yaml",)))
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "omnisummary-dev-digest")
        with pytest.raises(FileNotFoundError, match="deployed image"):
            Config.load()

    def test_a_missing_config_falls_back_to_the_tracked_template(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shared.config.Path", _ConfigDirRedirect(tmp_path, keep=("config-template.yaml",)))
        config = Config.load()
        assert config.collectors.web_search.trend_searches == (
            Config.from_yaml(str(CONFIG_TEMPLATE)).collectors.web_search.trend_searches
        )

    def test_the_fallback_is_a_real_config_not_code_defaults(self):
        # What the CI image check asserts: the template carries no live source lists (deliberately),
        # but it does carry the trend searches, whose code default is empty. So "a config file backed
        # this load" is checkable, and it is what distinguishes the fallback from bare defaults.
        assert Config().collectors.web_search.trend_searches == []
        assert Config.from_yaml(str(CONFIG_TEMPLATE)).collectors.web_search.trend_searches

    def test_no_config_at_all_raises_instead_of_returning_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shared.config.Path", _ConfigDirRedirect(tmp_path, keep=()))
        with pytest.raises(FileNotFoundError, match="No config found"):
            Config.load()


class _ConfigDirRedirect:
    """Stand-in for `shared.config.Path` that points Config.load()'s config dir at a temp directory,
    optionally pre-seeded with copies of the real config files. Only the `Path(__file__)` call inside
    load() is redirected; every other use of Path stays real."""

    def __init__(self, tmp_path, *, keep: tuple[str, ...]):
        self._config_dir = tmp_path / "config"
        self._config_dir.mkdir()
        for name in keep:
            (self._config_dir / name).write_text((CONFIG_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")

    def __call__(self, *_args, **_kwargs):
        return self

    @property
    def parent(self):
        return self

    def __truediv__(self, other):
        return self._config_dir if other == "config" else self._config_dir / other


class TestCollectionWindowCoversTheGapBetweenRuns:
    """The cutoff is anchored at midnight at the END of the digest date, but the cron collects hours
    before that midnight. All five sources shipped lookback_hours 24 against a 10:00 UTC (19:00 KST)
    cron, so items published 19:00-24:00 KST were unpublished when that day's run collected and
    already before the next run's cutoff: five hours of every day, in no digest ever."""

    def test_a_config_edit_cannot_reopen_the_hole(self):
        with pytest.raises(ValidationError, match="look back less than"):
            Config(collectors={"rss": {"lookback_hours": 24}})

    def test_a_multi_run_cron_expression_is_not_second_guessed(self):
        # "*/6" has no single gap between runs, so there is no floor to derive; the check steps aside
        # rather than inventing one.
        assert Config(aws={"digest_cron_hour": "*/6"}, collectors={"rss": {"lookback_hours": 1}})

    @pytest.mark.parametrize("source_name", sorted(COLLECTOR_NAMES))
    def test_no_source_accepts_a_window_of_zero_hours(self, source_name):
        # web_search and rsshub used to re-declare `lookback_hours: int = 72`, which replaces the
        # FieldInfo wholesale and dropped the ge=1 with it: those two accepted a NEGATIVE window while
        # the other three failed loudly. The constraint is declared once, so it holds for all five.
        with pytest.raises(ValidationError):
            Config(collectors={source_name: {"lookback_hours": 0}})

    def test_a_weekly_run_needs_the_week_plus_the_evening_after_it(self):
        # Friday 04:00 UTC = 13:00 KST: 7 days back to last Friday's run, plus the 11h from 13:00 to midnight.
        weekly = {"digest_cron_hour": "4", "digest_cron_weekday": "FRI"}
        quiet = {name: {"enabled": False} for name in COLLECTOR_NAMES}
        with pytest.raises(ValidationError, match="179h"):
            Config(
                aws=weekly,
                collectors={**quiet, "rss": {"lookback_hours": 178}},
                pipeline={"published_url_ttl_days": 14},
            )
        assert Config(
            aws=weekly, collectors={**quiet, "rss": {"lookback_hours": 179}}, pipeline={"published_url_ttl_days": 14}
        )

    def test_a_disabled_source_needs_no_window(self):
        # It collects nothing, so its window cannot leave a hole; only an enabled one is held to the floor.
        assert Config(collectors={"rss": {"enabled": False, "lookback_hours": 1}})

    def test_the_url_ledger_must_outlive_the_gap_between_runs(self):
        weekly = {"digest_cron_hour": "4", "digest_cron_weekday": "FRI"}
        quiet = {name: {"enabled": False} for name in COLLECTOR_NAMES}
        with pytest.raises(ValidationError, match="published_url_ttl_days"):
            Config(aws=weekly, collectors=quiet, pipeline={"published_url_ttl_days": 7})
        assert Config(aws=weekly, collectors=quiet, pipeline={"published_url_ttl_days": 8})

    @pytest.mark.parametrize(
        ("weekday", "days"),
        [("*", 1), ("FRI", 7), ("6", 7), ("fri", 7)],
    )
    def test_the_gap_between_runs_follows_the_day_of_week(self, weekday, days):
        assert AWSConfig(digest_cron_weekday=weekday).days_between_runs == days

    @pytest.mark.parametrize("weekday", ["?", "L", "6#3", "6L", "FRY", "8", "", "MON,", "MON,THU", "MON-FRI"])
    def test_a_day_of_week_with_no_fixed_gap_is_refused_at_load(self, weekday):
        with pytest.raises(ValidationError, match="digest_cron_weekday"):
            AWSConfig(digest_cron_weekday=weekday)

    def test_an_earlier_run_needs_a_wider_window(self):
        # A 06:00 KST run is 42h from the previous run's clock time to this run's reference midnight.
        with pytest.raises(ValidationError, match="42h"):
            Config(aws={"digest_cron_hour": "21"})  # 21:00 UTC = 06:00 KST


@pytest.mark.parametrize(("quota", "types"), [(2, []), (5, ["research"])])
def test_a_primary_quota_needs_its_sources_and_leaves_room(quota, types):
    with pytest.raises(ValueError):
        PipelineConfig(primary_quota=quota, primary_source_types=types, top_n=5)


class TestPersonaIsOptIn:
    """A fork that copies only the code gets no countdown, no mascot and no topic tag; the templates carry the
    original account's as examples."""

    def test_the_code_defaults_carry_no_account_identity(self):
        p = PipelineConfig()
        assert (p.countdown_date, p.countdown_template, p.countdown_after) == ("", "", "")
        assert p.visual_character_enabled is False and p.visual_character_reference == ""
        assert p.visual_character_brief == "" and p.threads_topic_tag == ""
        assert AgentConfig().research_voice_notes == [] and p.digest_voice_guidance == ""

    def test_a_mascot_needs_its_sheet_and_description(self):
        with pytest.raises(ValidationError, match="visual_character_enabled needs"):
            PipelineConfig(visual_character_enabled=True, visual_character_reference="assets/persona.jpg")

    def test_a_countdown_needs_its_wording(self):
        with pytest.raises(ValidationError, match="countdown_date needs"):
            PipelineConfig(countdown_date="2030-01-01")

    def test_the_default_state_bucket_name_is_unique_per_account_and_region(self):
        from shared.naming import state_bucket_name

        assert state_bucket_name("", "omnisummary", "dev", "123456789012", "eu-west-1") == (
            "omnisummary-dev-state-123456789012-eu-west-1"
        )
        assert state_bucket_name("mine", "omnisummary", "dev", "123456789012", "eu-west-1") == "mine"


def test_a_countdown_date_must_be_a_date():
    with pytest.raises(ValidationError, match="not a YYYY-MM-DD date"):
        PipelineConfig(countdown_date="2030-13-45", countdown_template="{days}")


def test_research_voice_notes_need_a_persona():
    config = Config()
    with pytest.raises(ValidationError, match="research_voice_notes season a persona"):
        Config.model_validate({**config.model_dump(), "agent": {"research_voice_notes": ["wit"]}})


def test_a_default_bucket_name_too_long_for_s3_is_refused():
    with pytest.raises(ValidationError, match="too long for the default bucket name"):
        AWSConfig(project_name="a-very-long-project-name-here", stage="staging-two", region="ap-southeast-5")
    AWSConfig(project_name="a-very-long-project-name-here", stage="staging-two", state_bucket_name="mine")


class TestModelOverrides:
    """OMNISUMMARY_MODELS picks a run's models without editing a config file, validated like the file."""

    def test_a_bare_id_sets_the_default_and_pairs_set_stages(self):
        from shared.config import Config, with_model_overrides
        from shared.models import ModelStage

        config = with_model_overrides(Config(), "openai.gpt-6.2-sol, ranking=anthropic.claude-opus-5-5")
        assert config.models.default == "openai.gpt-6.2-sol"
        assert config.models.for_stage(ModelStage.RANKING) == "anthropic.claude-opus-5-5"
        assert config.models.for_stage(ModelStage.TOKEN_COUNT) == "anthropic.claude-sonnet-4-6"
        assert with_model_overrides(Config(), "  ") == Config()

    def test_an_unknown_stage_or_unregistered_model_fails_at_load(self):
        from shared.config import Config, with_model_overrides

        with pytest.raises(ValueError):
            with_model_overrides(Config(), "bogus=openai.gpt-6.2-sol")
        with pytest.raises(ValueError, match="not registered"):
            with_model_overrides(Config(), "openai.gpt-6.3-astra")

    def test_load_applies_the_environment(self, monkeypatch):
        from shared.config import MODELS_ENV, Config

        monkeypatch.setenv(MODELS_ENV, "digest=openai.gpt-6.2-astra")
        assert Config.load().models.stages["digest"] == "openai.gpt-6.2-astra"


def test_an_edition_name_is_checked_before_it_names_a_file():
    from shared.config import Config

    with pytest.raises(ValueError, match="lowercase letters and digits"):
        Config.load("../outside")
