import pytest
from pydantic import ValidationError

from pearch.schema import CustomFilters


@pytest.mark.parametrize("minimum,maximum", [(None, None), (0, 0), (100, 500)])
def test_connections_filters_serialize_independently_of_followers(minimum, maximum):
    filters = CustomFilters(
        min_linkedin_connections=minimum,
        max_linkedin_connections=maximum,
        min_linkedin_followers=1000,
        max_linkedin_followers=2000,
    ).model_dump(exclude_none=True)

    assert filters["min_linkedin_followers"] == 1000
    assert filters["max_linkedin_followers"] == 2000
    assert filters.get("min_linkedin_connections") == minimum
    assert filters.get("max_linkedin_connections") == maximum


@pytest.mark.parametrize("field", ["min_linkedin_connections", "max_linkedin_connections"])
def test_connections_filters_reject_negative_counts(field):
    with pytest.raises(ValidationError):
        CustomFilters(**{field: -1})
