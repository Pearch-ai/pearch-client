import pytest
from pydantic import ValidationError

from pearch import ProfileSearchFeedback, V2SearchRequest
from pearch.schema import V2SearchResponse


def test_profile_feedback_round_trips_through_search_models():
    positive = ProfileSearchFeedback(docid="seller", label="positive", feedback="")
    negative = {"docid": "account-manager", "label": "negative", "feedback": "Managed renewals only"}
    request = V2SearchRequest(query="SaaS sellers", feedback=[positive, negative])

    assert request.model_dump(exclude_none=True, by_alias=True) == {
        "query": "SaaS sellers",
        "feedback": [positive.model_dump(), negative],
    }

    analysis = [{
        "search_requirement": "Has closed new-logo deals",
        "must_have": False,
        "source": "feedback",
        "assessments": [
            {"docid": "seller", "decision": "match", "reason_excerpt": None},
            {"docid": "account-manager", "decision": "miss", "reason_excerpt": "Managed renewals only"},
        ],
    }]
    response = V2SearchResponse.model_validate({"status": "Done", "feedback_analysis": analysis})
    assert response.feedback_analysis[0].assessments[1].decision == "miss"
    assert response.model_dump(exclude_unset=True) == {"status": "Done", "feedback_analysis": analysis}


@pytest.mark.parametrize("feedback", [
    "prefer enterprise sales",
    [{"docid": "seller", "label": "positive"}],
    [{"docid": "seller", "label": "neutral", "feedback": ""}],
    [{"docid": "seller", "label": "positive", "feedback": "", "company": "Acme"}],
    [{"docid": f"seller-{i}", "label": "positive", "feedback": ""} for i in range(11)],
])
def test_search_rejects_invalid_profile_feedback(feedback):
    with pytest.raises(ValidationError):
        V2SearchRequest(query="SaaS sellers", feedback=feedback)
