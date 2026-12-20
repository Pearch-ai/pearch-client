import pytest

from pearch.schema import V1ProfileResponse, V2SearchResponse


@pytest.mark.parametrize("response_model", [V1ProfileResponse, V2SearchResponse])
@pytest.mark.parametrize(
    "employment_type", ["Contract", "Freelance", "Self-employed", "Full-time", None]
)
def test_role_employment_type_survives_response_parsing(response_model, employment_type):
    role = {"title": "Designer"}
    if employment_type is not None:
        role["employment_type"] = employment_type
    profile = {
        "experiences": [
            {"company_info": {"name": "Example"}, "company_roles": [role]}
        ]
    }
    if response_model is V1ProfileResponse:
        response = response_model.model_validate({"profile": profile})
        parsed_profile = response.profile
    else:
        response = response_model.model_validate(
            {"search_results": [{"docid": "employment-type", "profile": profile}]}
        )
        parsed_profile = response.search_results[0].profile

    parsed_role = parsed_profile.experiences[0].company_roles[0]
    assert parsed_role.employment_type == employment_type
    assert parsed_role.model_dump(exclude_none=True).get("employment_type") == employment_type


@pytest.mark.parametrize("years", [None, 3.5])
def test_profiles_keep_internship_years_separate_from_professional_tenure(years):
    profile = {"total_experience_years": years, "internship_experience_years": 0.5}
    direct = V1ProfileResponse.model_validate({"profile": profile})
    search = V2SearchResponse.model_validate({"search_results": [{"docid": "example", "profile": profile}]})
    for parsed in [direct.profile, search.search_results[0].profile]:
        assert parsed.total_experience_years == years
        assert parsed.internship_experience_years == 0.5
