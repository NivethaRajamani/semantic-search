from semantic_search.preprocessing import clean_text, preprocess, tokenize_text


def test_clean_text_lowercases_and_strips_symbols():
    assert clean_text("  Reset   my PASSWORD!!  (now) ") == "reset my password now"


def test_stopwords_removed_but_negations_kept():
    tokens = tokenize_text(clean_text("I can not access the account without a code"))
    assert "not" in tokens and "without" in tokens
    assert "the" not in tokens and "i" not in tokens


def test_one_character_tokens_dropped():
    assert tokenize_text("a b cd") == ["cd"]


def test_query_and_document_share_one_pipeline():
    assert preprocess("Reset the PASSWORD") == preprocess("reset password")
