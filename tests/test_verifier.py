import pytest
from conftest import DeterministicEmbeddings

from semcache import SemanticCache
from semcache.verifier import DeterministicVerifier


class RejectAll:
    def verify(self, query, candidate, similarity, context):
        return False


def test_custom_verifier_can_reject_candidate(tmp_path):
    cache = SemanticCache(tmp_path / "v.db", embedding_provider=DeterministicEmbeddings(), verifier=RejectAll())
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
        ("Rewrite this paragraph formally", "Rewrite this paragraph casually"),
        ("Start the deployment", "Stop the deployment"),
        ("Approve invoice 4812", "Reject invoice 4812"),
    ],
)
def test_deterministic_verifier_rejects_high_impact_lexical_changes(left, right):
    assert not DeterministicVerifier.text_compatible(left, right)
