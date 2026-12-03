"""Tests for native conflict claim detection."""

import pytest

from lightrag.conflict_governance.detection import (
    ClaimExtractionError,
    compare_claims,
    extract_claims,
    match_key,
)


def _make_llm(response: str):
    calls: list[str] = []

    async def llm(prompt: str) -> str:
        calls.append(prompt)
        return response

    return llm, calls


def _claim(**overrides) -> dict:
    claim = {
        "subject": "Acme",
        "predicate": "revenue",
        "value": "1.2M",
        "scope": "",
        "quote": "Acme revenue was 1.2M.",
    }
    claim.update(overrides)
    return claim


@pytest.mark.offline
@pytest.mark.asyncio
async def test_deterministic_claims_with_exact_quotes():
    text = "Acme Corp was founded in 1990. Acme's headquarters is in Boston."
    llm, _ = _make_llm("[]")

    claims = await extract_claims(text, llm)

    founded = next(c for c in claims if c["predicate"] == "founded")
    assert founded["subject"] == "Acme Corp"
    assert founded["value"] == "in 1990"
    assert founded["scope"] == ""
    assert founded["quote"] in text

    hq = next(c for c in claims if c["predicate"] == "headquarters")
    assert hq["subject"] == "Acme"
    assert hq["value"] == "in Boston"
    assert hq["quote"] == "Acme's headquarters is in Boston."


@pytest.mark.offline
@pytest.mark.asyncio
async def test_copula_assertion_and_scope_clause():
    text = "Acme is profitable, according to the 2023 annual report."
    llm, _ = _make_llm("[]")

    claims = await extract_claims(text, llm)

    assert claims == [
        {
            "subject": "Acme",
            "predicate": "is",
            "value": "profitable",
            "scope": "the 2023 annual report",
            "quote": text,
        }
    ]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_llm_claim_is_validated_and_kept():
    text = "Acme's revenue in 2023 was $1.2M."
    response = (
        '[{"subject": "Acme Corp", "predicate": "revenue", "value": "$1.2M", '
        '"scope": "2023", "quote": "Acme\'s revenue in 2023 was $1.2M."}]'
    )
    llm, calls = _make_llm(response)

    claims = await extract_claims(text, llm)

    assert claims == [
        {
            "subject": "Acme Corp",
            "predicate": "revenue",
            "value": "$1.2M",
            "scope": "2023",
            "quote": text,
        }
    ]
    assert text in calls[0]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_code_fenced_and_wrapped_json_are_accepted():
    text = "Beta was founded in 2001."
    fenced = '```json\n{"claims": [{"subject": "Beta", "predicate": "founded", "value": "in 2001", "quote": "Beta was founded in 2001."}]}\n```'
    llm, _ = _make_llm(fenced)

    claims = await extract_claims(text, llm)

    assert len(claims) == 1
    assert claims[0]["subject"] == "Beta"
    assert claims[0]["scope"] == ""


@pytest.mark.offline
@pytest.mark.asyncio
async def test_whitespace_variant_quote_recovers_source_spacing():
    text = "Acme   is   based in Boston."
    response = (
        '[{"subject": "Acme", "predicate": "location", "value": "Boston", '
        '"quote": "Acme is based in Boston."}]'
    )
    llm, _ = _make_llm(response)

    claims = await extract_claims(text, llm)

    assert claims[0]["quote"] == text
    assert claims[0]["quote"] in text


@pytest.mark.offline
@pytest.mark.asyncio
async def test_numeric_llm_value_is_coerced_to_string():
    text = "Acme has 500 employees."
    response = (
        '[{"subject": "Acme", "predicate": "employees", "value": 500, '
        '"quote": "Acme has 500 employees."}]'
    )
    llm, _ = _make_llm(response)

    claims = await extract_claims(text, llm)

    assert claims[0]["value"] == "500"
    assert isinstance(claims[0]["value"], str)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_empty_text_returns_empty_without_calling_llm():
    llm, calls = _make_llm("should not be used")

    claims = await extract_claims("   \n ", llm)

    assert claims == []
    assert calls == []


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "I cannot answer that.",
        "",
        '{"claims": "not a list"}',
        '[{"subject": "Acme"}]',
        '[{"subject": 5, "predicate": "x", "value": "y", "quote": "Acme was founded in 1990."}]',
        '[{"subject": "Acme", "predicate": "founded", "value": "1990", "quote": "No such quote."}]',
        '[{"subject": "Acme", "predicate": "founded", "value": "1990"}]',
        "[not json at all]",
    ],
)
async def test_malformed_responses_raise_retryable_error(response):
    text = "Acme was founded in 1990."
    llm, _ = _make_llm(response)

    with pytest.raises(ClaimExtractionError):
        await extract_claims(text, llm)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_llm_value_must_be_grounded_in_quote():
    text = "Acme has 500 employees."
    response = (
        '[{"subject": "Acme", "predicate": "employees", "value": "50", '
        '"quote": "Acme has 500 employees."}]'
    )
    llm, _ = _make_llm(response)

    with pytest.raises(ClaimExtractionError, match="not grounded"):
        await extract_claims(text, llm)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_markdown_table_rows_become_claims_with_row_quotes():
    text = (
        "| subject | field | value | scope |\n"
        "|---|---|---|---|\n"
        "| Travel policy | hotel cap | 500 CNY | tier-1 cities |\n"
        "| Travel policy | claim deadline | 30 days | |\n"
    )
    llm, _ = _make_llm("[]")

    claims = await extract_claims(text, llm)

    assert [c["predicate"] for c in claims] == ["hotel cap", "claim deadline"]
    assert claims[0]["scope"] == "tier-1 cities"
    assert claims[1]["scope"] == ""
    for claim in claims:
        assert claim["quote"].startswith("|")
        assert claim["quote"] in text


@pytest.mark.offline
def test_claim_extraction_error_is_value_error():
    assert issubclass(ClaimExtractionError, ValueError)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_llm_duplicate_of_deterministic_claim_is_deduped():
    text = "Acme was founded in 1990."
    response = (
        '[{"subject": "Acme", "predicate": "founded", "value": "1990", '
        '"quote": "Acme was founded in 1990."}]'
    )
    llm, _ = _make_llm(response)

    claims = await extract_claims(text, llm)

    # The rule also yields "in 1990" for the exact same source assertion.
    # Keeping both would create a case against the quote itself.
    keys = [match_key(c) for c in claims]
    assert keys.count("acme::founded") == 1

    duplicate = (
        '[{"subject": "Acme", "predicate": "founded", "value": "in 1990", '
        '"quote": "Acme was founded in 1990."}]'
    )
    llm_dup, _ = _make_llm(duplicate)
    deduped = await extract_claims(text, llm_dup)

    assert len(deduped) == 1
    assert deduped[0]["value"] == "in 1990"


@pytest.mark.offline
def test_compare_equal_values_returns_none():
    left = _claim(value="$1,200", scope="2023")
    right = _claim(value="$1200", scope="2023")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_different_values_returns_reason():
    left = _claim(value="1.2M")
    right = _claim(value="1.5M")

    reason = compare_claims(left, right)

    assert reason is not None
    assert "1.2M" in reason
    assert "1.5M" in reason
    assert "Acme" in reason
    assert reason.startswith("Potential disagreement")


@pytest.mark.offline
def test_compare_predicate_aliases_are_comparable():
    left = _claim(predicate="CEO", value="Alice")
    right = _claim(predicate="chief executive officer", value="Bob")

    reason = compare_claims(left, right)

    assert reason is not None
    assert "Alice" in reason and "Bob" in reason


@pytest.mark.offline
def test_compare_subject_aliases_are_comparable():
    left = _claim(subject="The Acme Corp.", value="Boston")
    right = _claim(subject="Acme", value="New York")

    assert compare_claims(left, right) is not None


@pytest.mark.offline
def test_compare_different_subjects_returns_none():
    left = _claim(subject="Acme", value="Boston")
    right = _claim(subject="Globex", value="New York")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_different_predicates_returns_none():
    left = _claim(predicate="revenue", value="1.2M")
    right = _claim(predicate="employees", value="500")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_distinct_explicit_scopes_returns_none():
    left = _claim(value="1.2M", scope="2022")
    right = _claim(value="1.5M", scope="2023")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_overlapping_free_text_scopes_still_reports():
    left = _claim(value="500", scope="all employees")
    right = _claim(value="600", scope="employees in Shanghai")

    reason = compare_claims(left, right)

    assert reason is not None
    assert "all employees" in reason and "employees in Shanghai" in reason


@pytest.mark.offline
def test_compare_unicode_minus_and_signed_numbers_equivalent():
    assert compare_claims(_claim(value="−5"), _claim(value="-5")) is None
    assert compare_claims(_claim(value="+5"), _claim(value="5")) is None


@pytest.mark.offline
def test_compare_single_scope_mentions_scope_in_reason():
    left = _claim(value="1.2M", scope="2023")
    right = _claim(value="1.5M", scope="")

    reason = compare_claims(left, right)

    assert reason is not None
    assert "scope" in reason


@pytest.mark.offline
def test_compare_percent_normalization():
    left = _claim(subject="Acme", predicate="margin", value="50%")
    right = _claim(subject="Acme", predicate="margin", value="50 percent")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_case_and_whitespace_normalization():
    left = _claim(value="  BOSTON ")
    right = _claim(value="boston")

    assert compare_claims(left, right) is None


@pytest.mark.offline
def test_compare_never_asserts_truth():
    reason = compare_claims(_claim(value="1.2M"), _claim(value="1.5M"))

    assert reason is not None
    lowered = reason.lower()
    assert "false" not in lowered
    assert "true" not in lowered.replace("potential", "")


@pytest.mark.offline
def test_compare_rejects_non_dicts():
    with pytest.raises(TypeError):
        compare_claims("not a claim", _claim())


@pytest.mark.offline
def test_match_key_stable_across_alias_forms():
    alias_a = {"subject": "The Acme Corp.", "predicate": "CEO"}
    alias_b = {"subject": "Acme", "predicate": "Chief Executive Officer"}

    assert match_key(alias_a) == match_key(alias_b)
    assert match_key(alias_a) == match_key(alias_a)
    assert isinstance(match_key(alias_a), str)


@pytest.mark.offline
def test_match_key_distinguishes_fields():
    assert match_key(_claim(predicate="revenue")) != match_key(
        _claim(predicate="employees")
    )


@pytest.mark.offline
def test_match_key_ignores_value_and_scope():
    assert match_key(_claim(value="1", scope="2020")) == match_key(
        _claim(value="2", scope="2021")
    )
