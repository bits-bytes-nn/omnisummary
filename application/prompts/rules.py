"""Prompt text every edition shares: the Korean prose rules and the comic's look. They live with the prompts, not
in config, because changing any of them is a prompt change (a blind both-order eval decides it, CLAUDE.md) and no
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
# The aesthetic of every image. The physical half is what rendered comics got wrong (a robot seated on a ledge above the desks,
# a sign hanging in mid-air, a hand that does not hold its prop), so it is stated as a concrete
# rule set rather than "correct perspective".
VISUAL_STYLE_AESTHETIC: str = (
    "a clean, modern, polished Korean webtoon style with confident linework, soft cel shading and a "
    "harmonious palette. Physically plausible staging in every panel: one eye level and floor "
    "plane, every person and object resting on a surface or held in a hand that actually grips it, "
    "sizes consistent with distance, no floating signs or props, no impossible stacking, nothing "
    "passing through anything else, natural anatomy with five-fingered hands, and a drawn face with "
    "eyes and an expression on every person, background figures included"
)
# Appended to every art-director instruction. Real people may be drawn (editorial-cartoon
# practice), but a company or country is never an ethnically-coded human, and nothing humiliates or defames a
# real person: an always-on rule since the parody comics (owner's call 2026-12-13; it used to ride only on the
# moderation retry below).
VISUAL_GUARDRAILS: str = (
    "Recognisable depictions of real people are fine. Do NOT, however, personify a company or "
    "a country as an ethnically-coded human; use the real people involved, or the company's "
    "logo or product instead. Nothing humiliating, and nothing that could read as defamatory of a real person."
)
# Appended to the instruction when the image model's moderation blocks the first render,
# to soften tone before a single retry.
VISUAL_MODERATION_SOFTENING: str = (
    "IMPORTANT: keep it clearly safe-for-work and good-natured. "
    "Keep the real people, drawn as friendly caricatures in neutral, everyday actions; "
    "nothing violent or sexual."
)

# Kept deliberately LEAN: an over-specified sheet (fixed outfit down to the socks, a repeated
# "glasses pushed up on the forehead" gag) made every render converge on the same overfit image.
# We fix only a small identity core and explicitly invite daily variation; framing favors a
# waist-up shot because full-body figures are where gpt-image proportions/hands break most.
VISUAL_CHARACTER_SHEET: str = (
    "A recurring Korean man in his late 20s — a cute, earnest tech nerd, the narrator made "
    "visible. Keep him recognizable by just a FEW identity cues, drawn naturally: messy black "
    "hair with an upward cowlick; chunky rounded retro glasses worn normally ON HIS EYES; and a "
    "two-tone color-blocked knit cardigan (mustard + sage green) over a plain tee. Warm, bright, "
    "charming — never a dark-room hacker. Prefer a waist-up or medium shot so "
    "his face carries the moment; a full figure only when the composition needs it."
)
