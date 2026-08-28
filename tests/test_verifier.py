import pytest
from conftest import DeterministicEmbeddings

from waggle import Waggle
from waggle.verifier import DeterministicVerifier


class RejectAll:
    def verify(self, query, candidate, similarity, context):
        return False


def test_custom_verifier_can_reject_candidate(tmp_path):
    cache = Waggle(tmp_path / "v.db", embedding_provider=DeterministicEmbeddings(), verifier=RejectAll())
    cache.set("same", 1)
    result = cache.explain("same")
    assert not result.hit and result.candidates[0].reason == "verifier rejected"


def test_deterministic_verifier_preserves_real_paraphrases():
    assert DeterministicVerifier.text_compatible("Explain binary search", "How does binary search work?")
    assert DeterministicVerifier.text_compatible("Convert 10 kilometers to miles", "How many miles is 10 km?")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Retrieve the top five documents", "Retrieve the top ten documents"),
        ("Deploy commit ab12cd", "Deploy commit ef34gh"),
        ("Include archived records", "Do not include archived records"),
        ("Use version 12", "Use version 13"),
        ("What is the unrealized gain?", "What is the realized gain?"),
        ("Post a debit to cash", "Post a credit to cash"),
    ],
)
def test_deterministic_verifier_rejects_high_impact_lexical_changes(left, right):
    assert not DeterministicVerifier.text_compatible(left, right)
