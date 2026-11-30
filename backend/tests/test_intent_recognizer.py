import pytest

from app.core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel


def make_recognizer(threshold=0.5):
    recognizer = IntentRecognizer.__new__(IntentRecognizer)
    recognizer._embedding_enabled = True
    recognizer.threshold = threshold
    return recognizer


def vote(recognizer, llm, emb, pat):
    return recognizer._vote(
        {"intent": llm[0], "confidence": llm[1]},
        {"intent": emb[0], "confidence": emb[1]},
        {"intent": pat[0], "confidence": pat[1]},
    )


def test_pattern_cannot_refine_a_different_intent_group():
    intent, confidence, sources = vote(
        make_recognizer(),
        (IntentCategory.BILLING, 0.9),
        (IntentCategory.OTHER, 0.0),
        (IntentCategory.TECHNICAL_LOGIN, 0.5),
    )

    assert intent is IntentCategory.BILLING
    assert confidence == pytest.approx(0.63)
    assert "refined_by_pattern" not in sources


def test_coarse_and_fine_scores_choose_the_same_group_together():
    intent, confidence, sources = vote(
        make_recognizer(threshold=0.2),
        (IntentCategory.BILLING, 0.3),       # weighted score 0.21
        (IntentCategory.TECHNICAL_LOGIN, 0.9),  # weighted score 0.18
        (IntentCategory.TECHNICAL, 0.4),     # weighted score 0.04
    )

    assert intent is IntentCategory.TECHNICAL_LOGIN
    assert confidence == pytest.approx(0.22)
    assert "refined_by_pattern" not in sources


def test_pattern_can_still_refine_within_the_winning_group():
    intent, confidence, sources = vote(
        make_recognizer(),
        (IntentCategory.TECHNICAL, 0.8),
        (IntentCategory.OTHER, 0.0),
        (IntentCategory.TECHNICAL_LOGIN, 0.5),
    )

    assert intent is IntentCategory.TECHNICAL_LOGIN
    assert confidence == pytest.approx(0.61)
    assert sources["refined_by_pattern"] == pytest.approx(0.5)


def test_logistics_dispute_pattern_uses_specific_intent():
    recognizer = make_recognizer()

    result = recognizer._pattern_recognize("物流显示签收但我没收到")

    assert result["intent"] is IntentCategory.LOGISTICS_DISPUTE
    assert result["confidence"] >= 0.5


def test_tracking_number_is_extracted_as_logistics_entity():
    recognizer = make_recognizer()

    entities = recognizer._extract_entities("快递单号：SF1234567890，显示签收但没收到")

    assert entities["tracking_no"] == ["SF1234567890"]


def test_overdue_lost_package_with_repeated_followup_is_critical():
    recognizer = make_recognizer()

    urgency = recognizer._urgency(
        "快递超过7天没更新，我已经催了很多次",
        IntentCategory.LOGISTICS_LOST,
    )

    assert urgency is UrgencyLevel.CRITICAL
