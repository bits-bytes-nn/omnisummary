"""Prompt text every edition shares: the Korean prose rules and the comic's look. They live with the prompts, not
in config, because changing any of them is a prompt change (a blind both-order eval decides it, AGENTS.md) and no
edition sets its own; edition knobs (domain, audience, voice, rubric) stay in shared/config.py."""

# Korean prose conventions shared by EVERY Korean-output surface (daily digest + deep research).
# Kept in one place so the two features can't drift apart on register, anti-
# translationese, or the colon-enumeration ban. Composed into digest_language_rules and the
# research agent's <language> block.
_KOREAN_PROSE_RULES: str = (
    "- Write it in Korean first, not English thought put into Korean words. A Korean sentence has a "
    "concrete subject that does something: the company, the person, the model, with a verb. "
    "Machine-written Korean instead makes abstract nouns the actors ('관심이 성능에서 청구서로 옮겨 간다', "
    "'승부는 소유권에서 갈린다', '~가 변수가 된다', '~의 비용을 정한다') and ends on a maxim; say the plain "
    "thing a Korean reporter would say out loud. Drop redundant pronouns (그것은/이것은), passive voice "
    "and '~에 대해/~에 의해/~을 통해'.\n"
    "- Say what IS, directly. Do not build a sentence on the 'A가 아니라 B' / 'A보다 B' contrast "
    "unless someone actually claimed A; it is the most worn formula in machine-written commentary.\n"
    "- Do NOT glue two complete sentences together with punctuation Korean does not use that way. "
    "Not with a colon to introduce an enumeration ('핵심은 세 가지다: ...'), and not with a comma "
    "after a finished predicate ('성립한다, 그 순간이 오지 않으면 ...' / '시대다, 토큰이 곧 ...'). "
    "Once a clause ends in a final verb form the sentence is over: put a period and start a new "
    "one ('핵심은 세 가지다. 첫째는 ...'), or restructure so the first clause connects properly. "
    "A comma is fine INSIDE one sentence. "
    "Keep colons out of mid-prose entirely."
)
# The columnist register of the digest and the research report, on top of the prose rules.
KOREAN_STYLE_RULES: str = (
    _KOREAN_PROSE_RULES
    + "\n- Use the plain declarative '~다' columnist register consistently (e.g. '~했다', '~이다'); "
    "NEVER the honorific '~입니다/~습니다'. Do not mix the two registers."
)

# Korean editorial rules + translation glossary, the digest prompts' *Language* block. Korean-only is the
# intended product: the digest prompt states the Korean requirement itself.
DIGEST_LANGUAGE_RULES: str = (
    "- Write in Korean (95%+); English ONLY for proper nouns and untranslatable technical terms. "
    "Use ONE form per proper noun: company, product, model and person names keep their official "
    "Latin-script form (Anthropic, OpenAI, SoftBank, Simon Willison) even when the source "
    "transliterates them; a term not in the glossary below stays in Latin script. Make the particle after it agree with that "
    "written form (OpenAI는, GPT-5가).\n"
    "- Translate terms that have established Korean equivalents: architecture → 아키텍처, "
    "benchmark → 벤치마크, inference → 추론, training → 학습, deployment → 배포, "
    "weight → 가중치, parameter → 파라미터, token → 토큰, open-source → 오픈소스, "
    "pipeline → 파이프라인, optimization → 최적화, compression → 압축, memory → 메모리.\n"
    "- General words MUST be Korean: practitioner → 실무자, implication → 시사점, "
    "release → 출시/공개, breakthrough → 돌파구, approach → 접근법, ecosystem → 생태계.\n"
    "- If the original item title is in English, translate it to Korean for the display text.\n" + KOREAN_STYLE_RULES
)

# Panel continuity for the art director's brief.
VISUAL_STYLE_GUIDANCE: str = (
    "Multi-panel: the same characters, outfits and art style in every panel; each panel "
    "follows from the previous so the sequence reads in order without explanation, and every speech bubble's "
    "tail points at the character who says it."
)
# Appended to every art-director instruction. Real people may be drawn (editorial-cartoon
# practice), but a company or country is never an ethnically-coded human, and nothing humiliates or defames a
# real person: an always-on rule since the parody comics (owner's call 2026-12-13; it used to ride only on the
# moderation retry below). Since 2026-12-15 a private person is never named on the image (owner's call: an analyst's
# name appeared on a name tag).
VISUAL_GUARDRAILS: str = (
    "Recognisable depictions of real people are fine. Do NOT, however, personify a company or "
    "a country as an ethnically-coded human; use the real people involved, or the company's "
    "logo or product instead. Nothing humiliating. A real person says and does only what the story reports of them: a joke "
    "may exaggerate that, never add a claim, an endorsement or an admission, and a disputed account of them is shown as "
    "disputed or left out. "
    "Only a public figure is named on the image: a private person in the story (an analyst, an employee, a resident) "
    "appears by role or company, never by name on a tag, label or caption."
)
# Appended to the instruction when the image model's moderation blocks the first render,
# to soften tone before a single retry.
VISUAL_MODERATION_SOFTENING: str = (
    "IMPORTANT: keep it clearly safe-for-work and good-natured. "
    "Keep the real people, drawn as friendly caricatures in neutral, everyday actions; "
    "nothing violent or sexual."
)

# The editor's offer of the recurring narrator, only for an edition with a mascot (pipeline.visual_character_enabled):
# without one, "the narrator" in a synopsis had no look anywhere and the image model invented a stranger.
VISUAL_NARRATOR_OFFER = (
    " The digest's narrator, a recurring character, joins them (`use_character` true) only when he adds something "
    "they can't."
)
VISUAL_NARRATOR_NOTE = "; the narrator is just 'the narrator', his look is fixed elsewhere"

# The headings of the edition's recent closing remarks, in the editor's prompt and in the evidence step's (prompt text,
# pinned in tests/test_prompt_rules.py).
RECENT_REMARKS_HEADING = (
    "*Recent closing remarks (this edition)* — the conclusions the last few days closed on; give "
    "each story's implication its own conclusion rather than one of these:"
)
RECENT_VIEWS_HEADING = (
    "*Recent views (this edition)* — the conclusions the last few days closed on; give each "
    "story's view its own conclusion rather than one of these:"
)
