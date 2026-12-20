#!/usr/bin/env python3
"""Parallel API endpoint testing script.
Tests multiple endpoints concurrently with configurable host and API key.
"""
import asyncio
import logging
import os
import pytest
import json
from typing import Any, Literal
import time
import uuid

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from pearch.client import AsyncPearchClient, PearchAPIError, PearchValidationError
from pearch.schema import (
    V1FindMatchingJobsRequest,
    V1FindMatchingJobsResponse,
    V1ProfileRequest,
    V1ProfileResponse,
    V1ApiCallHistoryRequest,
    V1SearchRequest,
    V1UpsertJobsRequest,
    V1UpsertJobsResponse,
    V1ListJobsRequest,
    V1ListJobsResponse,
    V1DeleteJobsRequest,
    V1DeleteJobsResponse,
    V1UserResponse,
    InsightItem,
    V2SearchCompanyLeadsResponse,
    V2SearchRequest,
    V2SearchCompanyLeadsRequest,
    V2CompanyRequest,
    V2CompanyResponse,
    Job,
    V2SearchResponse,
    V2SearchStatusResponse,
    V2SearchCountRequest,
    CustomFilters,
    LocationCoordinateFilter,
    SearchRequirement,
    SearchRequirementStats,
    ApiKeyMetadata,
    OrganizationMember,
    OrganizationMemberApiKeys,
    OrganizationPendingInvite,
    OrganizationRole,
    UserInfo,
    V1ApiKeyCapabilitiesResponse,
    V1CreateApiKeyRequest,
    V1CreateOrganizationApiKeyResponse,
    V1InviteOrganizationMemberRequest,
    V1InviteOrganizationMemberResponse,
    V1OrganizationApiKeysResponse,
    V1OrganizationMembersResponse,
    V1ProfileBatchItem,
    V1ProfileBatchRequest,
    V1ProfileBatchResponse,
    V1UpdateOrganizationMemberRoleRequest,
    V1UpdateOrganizationMemberRoleResponse,
)

logger = logging.getLogger(__name__)

SEARCH_PAGE_SIZE = 5
TRANSIENT_PEARCH_API_STATUS_CODES = {429, 500, 502, 503, 504}


def test_custom_filters_accept_location_coordinate_radius():
    filters = CustomFilters(
        location_coordinates=[
            LocationCoordinateFilter(
                lat=37.7749,
                lng=-122.4194,
                radius_miles=25.5,
            )
        ]
    )

    assert filters.model_dump(exclude_none=True) == {
        "location_coordinates": [
            {
                "lat": 37.7749,
                "lng": -122.4194,
                "radius_miles": 25.5,
            }
        ]
    }


@pytest.mark.parametrize(
    "location_filter",
    [
        {"lat": 91, "lng": 0, "radius_miles": 10},
        {"lat": 0, "lng": 181, "radius_miles": 10},
        {"lat": 0, "lng": 0, "radius_miles": 0},
    ],
)
def test_custom_filters_reject_invalid_location_coordinate_radius(location_filter):
    with pytest.raises(ValidationError):
        CustomFilters(location_coordinates=[location_filter])


def test_v2_search_request_omits_server_default_fill_with_low_confidence_results():
    payload = V2SearchRequest(thread_id="thread-id").model_dump(exclude_none=True, by_alias=True)
    enabled_payload = V2SearchRequest(
        thread_id="thread-id",
        fill_with_low_confidence_results=True,
    ).model_dump(exclude_none=True, by_alias=True)
    disabled_payload = V2SearchRequest(
        thread_id="thread-id",
        fill_with_low_confidence_results=False,
    ).model_dump(exclude_none=True, by_alias=True)

    assert payload == {"thread_id": "thread-id"}
    assert disabled_payload == {"thread_id": "thread-id"}
    assert enabled_payload == {
        "thread_id": "thread-id",
        "fill_with_low_confidence_results": True,
    }


def test_owner_managed_api_key_schemas():
    metadata = ApiKeyMetadata(
        id="9ea5c01e-fac8-4aaf-9137-d2954afac230",
        name="Production",
        preview="pk_abc…1234",
        created_at="2026-07-20T12:00:00Z",
        last_used_at=None,
        revoked_at=None,
    )
    response = V1OrganizationApiKeysResponse(
        organization_id="1ad448f6-aa55-455f-a369-c26070b3fe80",
        members=[
            OrganizationMemberApiKeys(
                user_id="d3297401-bb9b-48c0-ae5e-d481159e6d4e",
                email="member@example.com",
                role="member",
                api_keys=[metadata],
            )
        ],
    )

    assert response.members[0].api_keys[0] == metadata


def test_owner_managed_api_key_create_and_capabilities_schemas():
    request = V1CreateApiKeyRequest(name="Production")
    response = V1CreateOrganizationApiKeyResponse(
        api_key="pk_secret",
        id="9ea5c01e-fac8-4aaf-9137-d2954afac230",
        name=request.name,
        preview="pk_sec…cret",
        created_at="2026-07-20T12:00:00Z",
        member_user_id="d3297401-bb9b-48c0-ae5e-d481159e6d4e",
        organization_id="1ad448f6-aa55-455f-a369-c26070b3fe80",
    )
    capabilities = V1ApiKeyCapabilitiesResponse(
        owner_managed_member_keys=True,
        version=2,
    )

    assert response.member_user_id == "d3297401-bb9b-48c0-ae5e-d481159e6d4e"
    assert capabilities.owner_managed_member_keys is True
    assert UserInfo(api_key="existing-key").api_key == "existing-key"


def test_api_call_history_accepts_specific_api_key_filter():
    request = V1ApiCallHistoryRequest(api_key="pk_specific")

    assert request.model_dump(exclude_none=True)["api_key"] == "pk_specific"


def test_organization_members_response_schema():
    response = V1OrganizationMembersResponse(
        organization_id="1ad448f6-aa55-455f-a369-c26070b3fe80",
        members=[
            OrganizationMember(
                user_id="d3297401-bb9b-48c0-ae5e-d481159e6d4e",
                email="member@example.com",
                name="Member Name",
                role=OrganizationRole.MEMBER,
                invited_by="4b8755c7-0688-46db-8175-cfbfa5dff5a5",
                created_at="2026-07-20T12:00:00Z",
            )
        ],
        pending_invites=[
            OrganizationPendingInvite(
                id="de2b3790-ddd7-4b0f-bf60-c34217c26375",
                email="invitee@example.com",
                role=OrganizationRole.VIEWER,
                expires_at="2026-07-27T12:00:00Z",
                invited_by="4b8755c7-0688-46db-8175-cfbfa5dff5a5",
            )
        ],
    )

    assert response.members[0].role == OrganizationRole.MEMBER
    assert response.pending_invites[0].role == OrganizationRole.VIEWER


def test_invite_organization_member_request_defaults_and_constraints():
    request = V1InviteOrganizationMemberRequest(email="invitee@example.com")

    assert request.model_dump(mode="json") == {
        "email": "invitee@example.com",
        "role": "member",
        "expires_in_days": 7,
    }

    for expires_in_days in (0, 31):
        with pytest.raises(ValidationError):
            V1InviteOrganizationMemberRequest(
                email="invitee@example.com",
                expires_in_days=expires_in_days,
            )

    with pytest.raises(ValidationError):
        V1InviteOrganizationMemberRequest(
            email="invitee@example.com",
            role="invalid",
        )


def test_invite_organization_member_response_schema():
    response = V1InviteOrganizationMemberResponse(
        invite_id="de2b3790-ddd7-4b0f-bf60-c34217c26375",
        email="invitee@example.com",
        role="admin",
        expires_at="2026-07-27T12:00:00Z",
        invite_token="invite-secret",
        invite_url="https://app.pearch.ai/invite/invite-secret",
    )

    assert response.role == OrganizationRole.ADMIN
    assert response.invite_token == "invite-secret"


def test_update_organization_member_role_schemas():
    request = V1UpdateOrganizationMemberRoleRequest(role="billing")
    response = V1UpdateOrganizationMemberRoleResponse(
        organization_id="1ad448f6-aa55-455f-a369-c26070b3fe80",
        user_id="d3297401-bb9b-48c0-ae5e-d481159e6d4e",
        updated=True,
        previous_role="member",
        role=request.role,
    )

    assert response.model_dump(mode="json")["previous_role"] == "member"
    assert response.model_dump(mode="json")["role"] == "billing"

    with pytest.raises(ValidationError):
        V1UpdateOrganizationMemberRoleRequest(role="invalid")


def test_company_request_requires_exactly_one_identifier():
    slug_request = V2CompanyRequest(linkedin_slug="openai")
    domain_request = V2CompanyRequest(domain="https://www.openai.com/about")

    assert slug_request.model_dump(exclude_none=True) == {"linkedin_slug": "openai"}
    assert domain_request.model_dump(exclude_none=True) == {
        "domain": "https://www.openai.com/about"
    }

    with pytest.raises(ValidationError):
        V2CompanyRequest()
    with pytest.raises(ValidationError):
        V2CompanyRequest(linkedin_slug="openai", domain="openai.com")
    with pytest.raises(ValidationError):
        V2CompanyRequest(linkedin_slug="")
    with pytest.raises(ValidationError):
        V2CompanyRequest(domain="")


def _is_live_pearch_api() -> bool:
    base_url = os.getenv("PEARCH_API_URL") or "https://api.pearch.ai/"
    return "api.pearch.ai" in base_url


def _skip_live_transient_api_error(exc: PearchAPIError, context: str) -> None:
    if (
        _is_live_pearch_api()
        and exc.status_code in TRANSIENT_PEARCH_API_STATUS_CODES
    ):
        pytest.skip(f"{context} returned transient HTTP {exc.status_code}: {exc}")


class MustHaveRequirementAlignment(BaseModel):
    requirement_alignment: list[Literal["full", "partial", "no"]]


MUST_HAVE_REQUIREMENT_ALIGNMENT_PROMPT = """Evaluate whether the candidate profile matches each must-have search requirement.

Use only explicit information from the candidate's profile. Do not infer or assume.

For each requirement, determine the alignment:
- "full": The requirement is fully met based on explicit evidence in the profile.
- "partial": The requirement is partially met or can be inferred from profile evidence.
- "no": The requirement is not aligned with the profile.

Return one alignment per requirement, in the same order.

Must-have requirements:
{requirements}

Candidate profile:
{profile}
"""


def _returned_must_have_requirements(response: V2SearchResponse) -> list[str]:
    stats = response.search_requirements_stats or []
    return [
        item.requirement
        for item in stats
        if isinstance(item, SearchRequirementStats) and item.must_have and item.requirement
    ]


def _score_from_must_have_alignment(alignment: list[str]) -> int:
    if not alignment:
        return 0
    if "no" in alignment:
        return 1
    if all(value == "full" for value in alignment):
        return 4
    full_count = sum(1 for value in alignment if value == "full")
    if full_count > len(alignment) / 2:
        return 3
    if all(value in ["full", "partial"] for value in alignment):
        return 2
    return 1


async def validate_must_have_requirements_with_openrouter(response: V2SearchResponse):
    if os.getenv("RUN_PEARCH_CLIENT_QUALITY_TESTS") != "1":
        logger.info("Not running client-side must-have scoring: RUN_PEARCH_CLIENT_QUALITY_TESTS is not set")
        return
    if not os.getenv("OPENROUTER_API_KEY"):
        logger.info("Not running client-side must-have scoring: OPENROUTER_API_KEY is not set")
        return

    from langchain_core.messages import HumanMessage
    from langchain_openrouter import ChatOpenRouter

    must_have_requirements = _returned_must_have_requirements(response)
    if not must_have_requirements:
        logger.info("Not running client-side must-have scoring: response has no returned must-have requirements")
        return
    logger.info(
        "Running client-side must-have scoring for %s profiles against %s must-have requirements",
        len(response.search_results or []),
        len(must_have_requirements),
    )

    model = ChatOpenRouter(
        model=os.getenv("OPENROUTER_TEST_MODEL", "anthropic/claude-sonnet-4.6"),
        timeout=30000,
        disable_streaming=True,
        max_retries=1,
    )
    structured_model = model.with_structured_output(
        MustHaveRequirementAlignment, method="json_schema", strict=True
    )
    failures = []

    for result in response.search_results or []:
        profile = result.profile.model_dump(mode="json", exclude_none=True) if result.profile else {}
        alignment = await structured_model.ainvoke(
            [
                HumanMessage(
                    content=MUST_HAVE_REQUIREMENT_ALIGNMENT_PROMPT.format(
                        requirements=json.dumps(must_have_requirements, ensure_ascii=False),
                        profile=json.dumps(profile, ensure_ascii=False),
                    )
                )
            ]
        )
        assert len(alignment.requirement_alignment) == len(must_have_requirements), (
            f"Expected one alignment per must-have requirement for {result.docid}: "
            f"{alignment.requirement_alignment}"
        )
        profile_score = _score_from_must_have_alignment(alignment.requirement_alignment)
        if result.score is not None and result.score >= 3 and profile_score < 2:
            failures.append(
                {
                    "docid": result.docid,
                    "linkedin_slug": result.profile.linkedin_slug if result.profile else None,
                    "score": result.score,
                    "requirement_alignment": alignment.requirement_alignment,
                    "must_have_requirements": must_have_requirements,
                }
            )

    assert not failures, f"Profiles with score >= 3 missed at least one must-have requirement: {failures}"


def generate_curl_command(client_method: str, request: Any) -> str:
    """Generate a curl command for reproducing the request."""
    # Map client methods to API endpoints and HTTP methods
    method_mapping = {
        "find_matching_jobs": ("POST", "v1/find_matching_jobs"),
        "get_profile": ("GET", "v1/profile"),
        "enrich_profiles": ("POST", "v1/profile/batch"),
        "api_call_history": ("GET", "v1/api_call_history"),
        "get_user": ("GET", "v1/user"),
        "search_v1": ("GET", "v1/search"),
        "upsert_jobs": ("POST", "v1/upsert_jobs"),
        "list_jobs": ("GET", "v1/list_jobs"),
        "delete_jobs": ("POST", "v1/delete_jobs"),
        "search": ("POST", "v2/search"),
        "search_company_leads": ("POST", "v2/search_company_leads"),
        "get_company": ("GET", "v2/company"),
        "search_count": ("POST", "v2/search/count"),
        "search_submit": ("POST", "v2/search"),
        "get_search_status": ("GET", "v2/search/status"),
    }

    if client_method not in method_mapping:
        return f"# Unable to generate curl for {client_method}"

    http_method, endpoint = method_mapping[client_method]
    base_url = os.getenv("PEARCH_API_URL") or "https://api.pearch.ai/"
    api_key = os.getenv("PEARCH_API_KEY")
    token = os.getenv("PEARCH_TEST_KEY")
    
    if client_method == "get_search_status":
        url = f"{base_url.rstrip('/')}/{endpoint}/{request['task_id']}"
    else:
        url = f"{base_url.rstrip('/')}/{endpoint}"

    curl_parts = ["curl", "-X", http_method]
    curl_parts.extend(["-H", f"'Authorization: Bearer {api_key}'"])
    curl_parts.extend(["-H", "'Content-Type: application/json'"])

    if token:
        curl_parts.extend(["-H", f"'X-Test-Secret: {token}'"])

    if http_method == "POST" and hasattr(request, "model_dump"):
        body = request.model_dump(exclude_none=True, by_alias=True)
        if client_method == "search_submit":
            body["async"] = True
        request_json = json.dumps(body)
        curl_parts.extend(["-d", f"'{request_json}'"])
    elif http_method == "GET" and request is not None and hasattr(request, "model_dump"):
        params = request.model_dump(exclude_none=True)
        query_string = "&".join([f"{k}={v}" for k, v in params.items()])
        if query_string:
            url += f"?{query_string}"

    curl_parts.append(f"'{url}'")
    logger.info(" ".join(curl_parts))


def generate_threads_runs_stream_curl(thread_id: str, assistant_id: str, input_data: dict, config: dict, stream_mode: list, stream_resumable: bool, on_disconnect: str) -> str:
    """Generate a curl command for threads/runs/stream endpoint."""
    base_url = os.getenv("PEARCH_API_URL") or "https://api.pearch.ai/"
    api_key = os.getenv("PEARCH_API_KEY")
    token = os.getenv("PEARCH_TEST_KEY")
    
    url = f"{base_url.rstrip('/')}/threads/{thread_id}/runs"
    
    query_params = [f"assistant_id={assistant_id}"]
    for mode in stream_mode:
        query_params.append(f"stream_mode={mode}")
    if stream_resumable:
        query_params.append("stream_resumable=true")
    if on_disconnect:
        query_params.append(f"on_disconnect={on_disconnect}")
    
    if query_params:
        url += "?" + "&".join(query_params)
    
    body_data = {
        "input": input_data,
        "config": config
    }
    body_json = json.dumps(body_data, separators=(',', ':'))
    
    curl_parts = ["curl", "-X", "POST", "-N"]
    curl_parts.extend(["-H", f"'Authorization: Bearer {api_key}'"])
    curl_parts.extend(["-H", "'Content-Type: application/json'"])
    
    if token:
        curl_parts.extend(["-H", f"'X-Test-Secret: {token}'"])
    
    curl_parts.extend(["-d", f"'{body_json}'"])
    curl_parts.append(f"'{url}'")
    
    curl_command = " ".join(curl_parts)
    logger.info(curl_command)
    return curl_command


async def get_credits():
    response: V1UserResponse = await AsyncPearchClient().get_user()
    return response.credits_remaining


async def assert_recorded_api_call_credits(
    response: V2SearchResponse,
    *,
    attempts: int = 10,
) -> None:
    """Assert this search's persisted charge without relying on global balance."""
    assert response.uuid, "Search response is missing uuid"
    assert response.credits_used is not None, "Search response is missing credits_used"

    recorded_call = None
    client = AsyncPearchClient()
    for attempt in range(attempts):
        history = await client.api_call_history(
            V1ApiCallHistoryRequest(limit=1000, paths=["/v2/search"])
        )
        recorded_call = next(
            (
                call
                for call in history.api_call_history or []
                if call.uuid == response.uuid
            ),
            None,
        )
        if recorded_call is not None:
            break
        if attempt + 1 < attempts:
            await asyncio.sleep(0.25)

    assert recorded_call is not None, (
        f"API call history does not contain search uuid {response.uuid}"
    )
    assert recorded_call.credits_used == response.credits_used, (
        f"Recorded credits differ for search {response.uuid}: "
        f"history={recorded_call.credits_used}, response={response.credits_used}"
    )


@pytest.mark.asyncio
async def test_find_matching_jobs():
    credits1 = await get_credits()
    request = V1FindMatchingJobsRequest(
        profile={
            "description": "I'm a Senior Silicon Design Engineer with strong background in computer engineering, hands-on silicon design experience, and deep understanding of the semiconductor industry."
        },
        limit=2,
    )
    generate_curl_command("find_matching_jobs", request)
    response: V1FindMatchingJobsResponse = await AsyncPearchClient().find_matching_jobs(request)
    assert response.jobs
    assert any(job.job_id for job in response.jobs)
    assert response.jobs[0].insights is not None, "Insights should be not None"
    assert response.jobs[0].insights.query_insights is not None, "Query insights should be not None"
    qi = response.jobs[0].insights.query_insights
    assert qi[0].rationale is not None and qi[0].rationale != "", "Rationale should be not None"
    assert qi[0].short_rationale is not None and qi[0].short_rationale != "", "Short rationale should be not None"
    assert qi[0].subquery is not None and qi[0].subquery != "", "Subquery should be not None"

    assert response.credits_used == len(response.jobs) * 1
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"


@pytest.mark.asyncio
async def test_profile():
    user_response: V1UserResponse = await AsyncPearchClient().get_user()
    credits1 = user_response.credits_remaining
    assert credits1 is not None
    assert user_response.pricing is not None
    pricing = {item.id: item.credits for item in user_response.pricing}
    request = V1ProfileRequest(docid="vslaykovsky", reveal_emails=True, reveal_phones=True)
    generate_curl_command("get_profile", request)
    response: V1ProfileResponse = await AsyncPearchClient().get_profile(request)
    assert response.credits_used == (
        pricing["email_cost"] * (0 if not response.profile.get_all_emails() else 1)
        + pricing["phone_cost"]
        * (0 if not response.profile.all_phone_numbers() else 1)
    )
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"

    request = V1ProfileRequest(docid="victorsunden", reveal_emails=True, high_freshness=True, reveal_phones=True, with_profile=True)
    generate_curl_command("get_profile", request)
    response: V1ProfileResponse = await AsyncPearchClient().get_profile(request)
    assert "victor" in response.profile.first_name.lower()
    assert response.credits_used == (
        pricing["realtime_profiles_cost"]
        + pricing["email_cost"]
        * (0 if not response.profile.get_all_emails() else 1)
        + pricing["phone_cost"]
        * (0 if not response.profile.all_phone_numbers() else 1)
        + pricing["profile_enrichment_cost"]
    )
    credits3 = await get_credits()
    assert credits2 - credits3 == response.credits_used, "Credits check failed"


@pytest.mark.asyncio
async def test_profile_batch():
    with pytest.raises(ValidationError, match="Provide exactly one"):
        V1ProfileBatchItem(docid="person", email="person@example.com")
    with pytest.raises(ValidationError, match="Duplicate profile identifier"):
        V1ProfileBatchRequest(
            profiles=[
                V1ProfileBatchItem(docid="person"),
                V1ProfileBatchItem(docid="PERSON"),
            ]
        )

    credits_before = await get_credits()
    request = V1ProfileBatchRequest(
        profiles=[
            V1ProfileBatchItem(reference_id="vlad", docid="vslaykovsky"),
            V1ProfileBatchItem(reference_id="victor", docid="victorsunden"),
        ],
        with_profile=True,
    )
    generate_curl_command("enrich_profiles", request)

    response: V1ProfileBatchResponse = await AsyncPearchClient().enrich_profiles(
        request
    )

    assert response.profiles_succeeded == 2
    assert response.profiles_failed == 0
    assert [result.reference_id for result in response.results] == ["vlad", "victor"]
    assert [result.input["docid"] for result in response.results] == [
        "vslaykovsky",
        "victorsunden",
    ]
    assert all(result.http == 200 for result in response.results)
    assert all(result.profile and result.profile.linkedin_slug for result in response.results)
    assert response.credits_used is not None
    assert response.credits_remaining is not None
    credits_after = await get_credits()
    assert credits_before - credits_after == response.credits_used, "Credits check failed"

@pytest.mark.asyncio
async def test_deprecated_v1_fast_search():
    """Deprecated compatibility check. Don't use search_v1. Use POST /v2/search via search()."""
    credits1 = await get_credits()
    request = V1SearchRequest(
        query="software engineer",
        limit=100,
        type="fast",
    )
    generate_curl_command("search_v1", request)
    response = await AsyncPearchClient().search_v1(request)
    assert response, "Expected /v1/search to return at least one profile"
    assert all(result.linkedin_slug for result in response)
    credits2 = await get_credits()
    assert credits1 - credits2 == len(response) * 1, "Credits check failed"

@pytest.mark.asyncio
async def test_upsert_jobs():
    credits1 = await get_credits()
    
    # Upsert 3 jobs
    request = V1UpsertJobsRequest(
        jobs=[
            Job(
                job_id="test_job_1",
                job_description="Senior Software Engineer for AI startup in LA",
            ),
            Job(
                job_id="test_job_2", 
                job_description="Frontend Developer with React experience",
            ),
            Job(
                job_id="test_job_3",
                job_description="DevOps Engineer with AWS and Kubernetes skills",
            )
        ]
    )
    generate_curl_command("upsert_jobs", request)
    response: V1UpsertJobsResponse = await AsyncPearchClient().upsert_jobs(request)
    assert response.credits_used == 3
    assert "success" in response.status.lower()
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"

    # List jobs to confirm all 3 jobs were created
    list_request = V1ListJobsRequest(limit=100)
    generate_curl_command("list_jobs", list_request)
    list_response: V1ListJobsResponse = await AsyncPearchClient().list_jobs(list_request)
    assert "success" in list_response.status.lower()
    
    # Check that our test jobs exist
    test_job_ids = {"test_job_1", "test_job_2", "test_job_3"}
    found_job_ids = {job.job_id for job in list_response.jobs if job.job_id in test_job_ids}
    assert len(found_job_ids) == 3, f"Expected 3 test jobs, found: {found_job_ids}"
    assert found_job_ids == test_job_ids, "All 3 test jobs should be present"
    
    # Get initial count for comparison after deletion
    initial_total_count = list_response.total_count
    
    # Delete 2 jobs: one with correct ID and one with incorrect ID
    delete_request = V1DeleteJobsRequest(job_ids=["test_job_1", "nonexistent_job_id"])
    generate_curl_command("delete_jobs", delete_request)
    delete_response: V1DeleteJobsResponse = await AsyncPearchClient().delete_jobs(delete_request)
    assert "success" in delete_response.status.lower()
    assert delete_response.deleted_count == 1, "Only 1 job should be deleted (the existing one)"
    
    # List jobs again to confirm only test_job_1 was deleted
    list_request2 = V1ListJobsRequest(limit=100)
    generate_curl_command("list_jobs", list_request2)
    list_response2: V1ListJobsResponse = await AsyncPearchClient().list_jobs(list_request2)
    assert "success" in list_response2.status.lower()
    
    # Check remaining test jobs
    remaining_test_job_ids = {job.job_id for job in list_response2.jobs if job.job_id in test_job_ids}
    expected_remaining = {"test_job_2", "test_job_3"}
    assert remaining_test_job_ids == expected_remaining, f"Expected jobs {expected_remaining}, found: {remaining_test_job_ids}"
    assert "test_job_1" not in remaining_test_job_ids, "test_job_1 should be deleted"
    
    # Verify total count decreased by 1
    assert list_response2.total_count == initial_total_count - 1, "Total count should decrease by 1"
     

 
def validate_credits(request: V2SearchRequest, response: V2SearchResponse | V2SearchStatusResponse):
    """
    Validate credits used in a search response.
    
    Args:
        request: The current request (may have None values when using thread_id)
        response: The search response
    """

    validate_requested_insights_items(request, response)

    search_results = response.search_results or []
    response_credit_values = {
        value
        for value in [response.credits_used, getattr(response, "credits_used_total", None)]
        if value is not None
    }
    charged_credits = [result.credits_charged for result in search_results if result.credits_charged is not None]
    if search_results and len(charged_credits) == len(search_results):
        expected_credits = sum(charged_credits)
        assert expected_credits in response_credit_values, f"{response.credits_used=} == {expected_credits=} or {getattr(response, 'credits_used_total', None)=} == {expected_credits=}"
        return

    type_val = request.type if request.type is not None else "pro"
    insights = request.insights if request.insights is not None else True
    high_freshness = request.high_freshness if request.high_freshness is not None else False
    profile_scoring = request.profile_scoring if request.profile_scoring is not None else True
    reveal_emails = request.reveal_emails if request.reveal_emails is not None else (request.show_emails if request.show_emails is not None else False)
    reveal_phones = request.reveal_phones if request.reveal_phones is not None else (request.show_phone_numbers if request.show_phone_numbers is not None else False)
    filter_out_no_emails = request.filter_out_no_emails if request.filter_out_no_emails is not None else (request.require_emails if request.require_emails is not None else False)
    filter_out_no_phones = request.filter_out_no_phones if request.filter_out_no_phones is not None else (request.require_phone_numbers if request.require_phone_numbers is not None else False)
    filter_out_no_phones_or_emails = request.filter_out_no_phones_or_emails if request.filter_out_no_phones_or_emails is not None else (request.require_phones_or_emails if request.require_phones_or_emails is not None else False)

    expected_credits = 0   
    for result in search_results:
        candidate_credits = 0
        profile_id = result.profile.linkedin_slug if result.profile and result.profile.linkedin_slug else "unknown"
        if type_val == "pro":
            candidate_credits += 5
            logger.info(f"{profile_id}: Incremented candidate_credits by 5 for type 'pro', total now {candidate_credits}")
        elif type_val == "fast":
            candidate_credits += 1
            logger.info(f"{profile_id}: Incremented candidate_credits by 1 for type 'fast', total now {candidate_credits}")
        if insights and result.insights:
            candidate_credits += 1
            logger.info(f"{profile_id}: Incremented candidate_credits by 1 for insights, total now {candidate_credits}")
        if high_freshness:
            candidate_credits += 2
            logger.info(f"{profile_id}: Incremented candidate_credits by 2 for high_freshness, total now {candidate_credits}")
        if profile_scoring and result.score is not None and type_val not in ("pro", "fast"):
            candidate_credits += 1
            logger.info(f"{profile_id}: Incremented candidate_credits by 1 for profile_scoring, total now {candidate_credits}")
        if reveal_emails and result.profile and result.profile.get_all_emails():
            candidate_credits += 6
            logger.info(f"{profile_id}: Incremented candidate_credits by 6 for reveal_emails, total now {candidate_credits}")
        if reveal_phones and result.profile and result.profile.phone_numbers:
            candidate_credits += 6
            logger.info(f"{profile_id}: Incremented candidate_credits by 6 for reveal_phones, total now {candidate_credits}")
        if filter_out_no_emails or filter_out_no_phones or filter_out_no_phones_or_emails:
            candidate_credits += 1
            logger.info(f"{profile_id}: Incremented candidate_credits by 1 for filter_out_no_emails or filter_out_no_phones or filter_out_no_phones_or_emails, total now {candidate_credits}")
        expected_credits += candidate_credits
        logger.info(f"{profile_id}: Added candidate_credits {candidate_credits} to expected_credits, expected_credits now {expected_credits}")
    assert expected_credits in response_credit_values, f"{response.credits_used=} == {expected_credits=} or {getattr(response, 'credits_used_total', None)=} == {expected_credits=}"


def _is_not_empty(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(_is_not_empty(item) for item in value)
    return value is not None


def validate_requested_insights_items(request: V2SearchRequest, response: V2SearchResponse | V2SearchStatusResponse):
    insights_enabled = request.insights if request.insights is not None else True
    if not insights_enabled or not request.insights_items:
        return

    requested_items = [
        item.value if isinstance(item, InsightItem) else item
        for item in request.insights_items
    ]
    query_insight_items = [
        item for item in requested_items if item != InsightItem.OVERALL_SUMMARY.value
    ]

    for result_idx, result in enumerate(response.search_results or []):
        assert result.insights is not None, f"Result {result_idx} is missing insights"
        if InsightItem.OVERALL_SUMMARY.value in requested_items:
            assert _is_not_empty(result.insights.overall_summary), f"Result {result_idx} has empty overall_summary"
        if query_insight_items:
            assert result.insights.query_insights, f"Result {result_idx} is missing query_insights"
        for insight_idx, query_insight in enumerate(result.insights.query_insights or []):
            for item in query_insight_items:
                value = getattr(query_insight, item)
                assert _is_not_empty(value), f"Result {result_idx} query insight {insight_idx} has empty {item}"



@pytest.mark.asyncio
async def test_v2_fast_search():
    credits1 = await get_credits()
    first_request = V2SearchRequest(
        query="Find me engineers in California speaking at least basic english working in software industry with experience at FAANG with 2+ years of experience and at least 500 followers and at least BS degree",
        type="fast",
        limit=SEARCH_PAGE_SIZE,
        reveal_emails=True,
        reveal_phones=True,
        insights=True,
        insights_items=[
            InsightItem.OVERALL_SUMMARY,
            InsightItem.RATIONALE,
            InsightItem.SHORT_RATIONALE,
        ],
        high_freshness=True,
        profile_scoring=True,
        filter_out_no_emails=True,
        filter_out_no_phones=True,        
    )
    generate_curl_command("search", first_request)
    response: V2SearchResponse = await AsyncPearchClient().search(first_request)
    assert len(response.search_results) == SEARCH_PAGE_SIZE
    assert any(result.profile.linkedin_slug for result in response.search_results)
    assert all(len(result.profile.get_all_emails()) > 0 for result in response.search_results)
    assert all(len(result.profile.all_phone_numbers()) > 0 for result in response.search_results)
    validate_credits(first_request, response)
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"



@pytest.mark.asyncio
async def test_v2_search_requirements():
    credits1 = await get_credits()
    request = V2SearchRequest(
        search_requirements=[
            SearchRequirement(search_requirement="software engineer", must_have=True),
            SearchRequirement(search_requirement="located in dallas", must_have=True),
            SearchRequirement(search_requirement="with a sense of humor", must_have=False),
        ],
        type="fast",
        limit=SEARCH_PAGE_SIZE,
    )
    generate_curl_command("search", request)
    response: V2SearchResponse = await AsyncPearchClient().search(request)
    assert len(response.search_results) == SEARCH_PAGE_SIZE
    assert all(result.profile.linkedin_slug for result in response.search_results)
    await validate_must_have_requirements_with_openrouter(response)
    validate_credits(request, response)
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"


@pytest.mark.asyncio
async def test_v2_pro_search_generic():
    logger.info("Running a first query: Find me engineers in California speaking at least basic english working in software industry with experience at FAANG with 2+ years of experience and at least 500 followers and at least BS degree")
    first_request = V2SearchRequest(
        query="Find me engineers in California speaking at least basic english working in software industry with experience at FAANG with 2+ years of experience and at least 500 followers and at least BS degree",
        limit=SEARCH_PAGE_SIZE,
        reveal_emails=True,
        reveal_phones=True,
        insights=True,
        insights_items=[
            InsightItem.OVERALL_SUMMARY,
            InsightItem.RATIONALE,
            InsightItem.SHORT_RATIONALE,
        ],
        high_freshness=True,
        profile_scoring=True,
        filter_out_no_emails=True,
        filter_out_no_phones=True,        
    )
    generate_curl_command("search", first_request)
    response: V2SearchResponse = await AsyncPearchClient().search(first_request)
    assert len(response.search_results) == SEARCH_PAGE_SIZE
    assert any(result.profile.linkedin_slug for result in response.search_results)
    assert all(len(result.profile.get_all_emails()) > 0 for result in response.search_results)
    assert all(len(result.profile.all_phone_numbers()) > 0 for result in response.search_results)
    first_page_slugs = [r.profile.linkedin_slug for r in response.search_results]
    thread_id = response.thread_id
    logger.info(f"First page slugs: {first_page_slugs}")
    await validate_must_have_requirements_with_openrouter(response)
    validate_credits(first_request, response)
    await assert_recorded_api_call_credits(response)

    # second page
    logger.info("Loading the second page")
    second_request = V2SearchRequest(
        limit=SEARCH_PAGE_SIZE,
        offset=SEARCH_PAGE_SIZE,
        thread_id=thread_id,
    )
    generate_curl_command("search", second_request)
    response: V2SearchResponse = await AsyncPearchClient().search(second_request)
    assert len(response.search_results) == SEARCH_PAGE_SIZE
    second_page_slugs = [r.profile.linkedin_slug for r in response.search_results]
    logger.info(f"Second page slugs: {second_page_slugs}")
    await validate_must_have_requirements_with_openrouter(response)
    validate_credits(first_request, response)
    await assert_recorded_api_call_credits(response)

    logger.info("Loading both pages together")
    show_more_request = V2SearchRequest(
        limit=2 * SEARCH_PAGE_SIZE,
        offset=0,
        thread_id=thread_id,
    )
    generate_curl_command("search", show_more_request)
    response: V2SearchResponse = await AsyncPearchClient().search(show_more_request)
    assert len(response.search_results) == 2 * SEARCH_PAGE_SIZE
    all_results = response.search_results
    all_result_slugs = [r.profile.linkedin_slug for r in all_results]
    logger.info(f"All results slugs: {all_result_slugs}")
    assert len(set(all_result_slugs)) == 2 * SEARCH_PAGE_SIZE
    assert set(all_result_slugs) == set(first_page_slugs + second_page_slugs)
    await validate_must_have_requirements_with_openrouter(response)
    validate_requested_insights_items(first_request, response)
    assert response.credits_used == 0, "Cached results should not cost any credits"
    await assert_recorded_api_call_credits(response)

    # Refining the query on an existing thread is a follow-up, not pagination, and
    # enable_thread_followup_queries is off by default: the request is rejected rather
    # than silently re-running the search under the original criteria.
    logger.info("Running a follow up query: who are at least 30 years old")
    third_request = V2SearchRequest(
        query="who are at least 30 years old",
        limit=SEARCH_PAGE_SIZE,
        thread_id=thread_id,
    )
    generate_curl_command("search", third_request)
    with pytest.raises(PearchValidationError):
        await AsyncPearchClient().search(third_request)

    # The thread still serves pages, and a page it already holds costs nothing.
    repeat_request = V2SearchRequest(limit=SEARCH_PAGE_SIZE, offset=SEARCH_PAGE_SIZE, thread_id=thread_id)
    response: V2SearchResponse = await AsyncPearchClient().search(repeat_request)
    assert [r.profile.linkedin_slug for r in response.search_results] == second_page_slugs
    assert response.credits_used == 0, "Cached results should not cost any credits"
    await assert_recorded_api_call_credits(response)


@pytest.mark.asyncio
async def test_v2_free_masked_search():
    # In free mode the response is masked even when the user has credits:
    # only id, masked name and location are surfaced from the profile (so a
    # candidate can't be re-identified by googling an exact quote), insights
    # are always on, and no credits are charged.
    request = V2SearchRequest(
        query="software engineers in San Francisco",
        limit=3,
        free=True,
    )
    generate_curl_command("search", request)

    client = AsyncPearchClient()
    try:
        raw = await client._make_request(
            method="POST",
            endpoint="v2/search",
            data=request.model_dump(exclude_none=True, by_alias=True),
        )
    except PearchAPIError as exc:
        _skip_live_transient_api_error(exc, "free masked search")
        raise
    response = V2SearchResponse(**raw)
    assert response.search_results, "Expected masked search results"

    allowed_profile_keys = {
        "uuid",
        "first_name",
        "middle_name",
        "last_name",
        "location",
    }
    cheat_vector_keys = (
        "linkedin_slug",
        "docid",
        "title",
        "summary",
        "experiences",
        "educations",
        "expertise",
        "picture_url",
        "awards",
        "certifications",
    )
    for result in raw["search_results"]:
        profile = result["profile"]
        leaked = set(profile.keys()) - allowed_profile_keys
        assert not leaked, f"Masked profile leaked non-whitelisted fields: {leaked}"
        for key in cheat_vector_keys:
            assert key not in profile, f"Masked profile must not expose '{key}'"
        uuid.UUID(profile["uuid"])
        # Name is masked: first character preserved, the rest replaced with 'x'.
        first_name = profile.get("first_name")
        assert first_name, "Masked profile must still expose a (masked) name"
        if len(first_name) > 1:
            assert set(first_name[1:]) == {"x"}, f"Name is not masked: {first_name}"
        # Insights are always on in free mode.
        assert result.get("insights"), "Insights must be present in free mode"

    # Free search never charges the user, even with a positive balance.
    assert response.credits_used == 0, "Free search must not charge credits"
    await assert_recorded_api_call_credits(response)


def validate_company_leads_credits(request: V2SearchCompanyLeadsRequest, response: V2SearchCompanyLeadsResponse):
    expected_credits = 0
    
    # Count companies and leads in response
    num_companies = len(response.search_results) if response.search_results else 0
    total_leads = 0
    
    if response.search_results:
        for company_result in response.search_results:
            if company_result.leads:
                total_leads += len(company_result.leads)
    
    # Company-level costs
    # company_query: 5 credits per company (required)
    company_credits = num_companies * 5
    expected_credits += company_credits
    logger.info(f"Added {company_credits} credits for {num_companies} companies (5 credits each), total now {expected_credits}")
    
    # company_high_freshness: 2 credits per company (optional)
    if request.company_high_freshness:
        company_freshness_credits = num_companies * 2
        expected_credits += company_freshness_credits
        logger.info(f"Added {company_freshness_credits} credits for company_high_freshness ({num_companies} companies * 2), total now {expected_credits}")
    
    # Lead-level costs (only if we have leads)
    if total_leads > 0:
        # lead_query: 2 credits per lead (optional, only if provided)
        if request.lead_query:
            lead_query_credits = total_leads * 2
            expected_credits += lead_query_credits
            logger.info(f"Added {lead_query_credits} credits for lead_query ({total_leads} leads * 2), total now {expected_credits}")
        
        # outreach_message_instruction: 3 credits per lead (optional, only if provided)
        if request.outreach_message_instruction:
            # Only count leads that actually have outreach messages
            leads_with_outreach = 0
            if response.search_results:
                for company_result in response.search_results:
                    if company_result.leads:
                        for lead in company_result.leads:
                            if lead.outreach_message:
                                leads_with_outreach += 1
            outreach_credits = leads_with_outreach * 3
            expected_credits += outreach_credits
            logger.info(f"Added {outreach_credits} credits for outreach_message_instruction ({leads_with_outreach} leads with outreach messages * 3), total now {expected_credits}")
        
        # reveal_emails: 3 credits per lead (optional)
        if request.reveal_emails:
            # Only count leads that actually have emails
            leads_with_emails = 0
            if response.search_results:
                for company_result in response.search_results:
                    if company_result.leads:
                        for lead in company_result.leads:
                            if lead.profile and lead.profile.get_all_emails():
                                leads_with_emails += 1
            email_credits = leads_with_emails * 3
            expected_credits += email_credits
            logger.info(f"Added {email_credits} credits for reveal_emails ({leads_with_emails} leads with emails * 3), total now {expected_credits}")
        
        # reveal_phones: 8 credits per lead (optional)
        if request.reveal_phones:
            # Only count leads that actually have phone numbers
            leads_with_phones = 0
            if response.search_results:
                for company_result in response.search_results:
                    if company_result.leads:
                        for lead in company_result.leads:
                            if lead.profile and lead.profile.phone_numbers:
                                leads_with_phones += 1
            phone_credits = leads_with_phones * 8
            expected_credits += phone_credits
            logger.info(f"Added {phone_credits} credits for reveal_phones ({leads_with_phones} leads with phones * 8), total now {expected_credits}")
        
        # filter_out_no_emails: 1 credit per candidate (optional)
        if request.filter_out_no_emails or request.filter_out_no_phones or request.filter_out_no_phones_or_emails:
            require_email_credits = total_leads * 1
            expected_credits += require_email_credits
            logger.info(f"Added {require_email_credits} credits for filter_out_* ({total_leads} leads * 1), total now {expected_credits}")
        
        # high_freshness: 1 credit per lead (optional)
        if request.high_freshness:
            freshness_credits = total_leads * 1
            expected_credits += freshness_credits
            logger.info(f"Added {freshness_credits} credits for high_freshness ({total_leads} leads * 1), total now {expected_credits}")
    
    logger.info(f"Final expected_credits: {expected_credits}, actual credits_used: {response.credits_used}")
    assert response.credits_used == expected_credits, "Credits check failed. Reported credits used <> credits charged"

@pytest.mark.asyncio
async def test_search_company_leads():
    credits1 = await get_credits()
    request = V2SearchCompanyLeadsRequest(
        company_query="ats companies",
        lead_query="c-levels and founders",
        outreach_message_instruction="<300 characters, email style, casual",
        limit=20,
        leads_limit=2,
        reveal_emails=True,
    )
    generate_curl_command("search_company_leads", request)
    response = await AsyncPearchClient().search_company_leads(request)
    assert any(company_result.score > 0 for company_result in response.search_results)
    assert any(
        lead.profile.linkedin_slug
        for company_result in response.search_results
        for lead in (company_result.leads or [])
    )
    validate_company_leads_credits(request, response)
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"


@pytest.mark.asyncio
async def test_company():
    user_response: V1UserResponse = await AsyncPearchClient().get_user()
    credits1 = user_response.credits_remaining
    assert credits1 is not None
    assert user_response.pricing is not None
    pricing = {item.id: item.credits for item in user_response.pricing}
    company_cost = pricing["company_enrichment_cost"]

    request = V2CompanyRequest(linkedin_slug="openai")
    generate_curl_command("get_company", request)
    response: V2CompanyResponse = await AsyncPearchClient().get_company(request)
    assert response.company is not None
    assert response.company.linkedin_slug == "openai" or (
        response.company.name and "openai" in response.company.name.lower()
    )
    assert response.credits_used in (0, company_cost)
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"

    request = V2CompanyRequest(domain="https://www.openai.com/about")
    generate_curl_command("get_company", request)
    response = await AsyncPearchClient().get_company(request)
    assert response.company is not None
    assert response.company.domain == "openai.com" or response.company.linkedin_slug == "openai"
    assert response.credits_used in (0, company_cost)
    credits3 = await get_credits()
    assert credits2 - credits3 == response.credits_used, "Credits check failed"


@pytest.mark.asyncio
async def test_deprecated_search_submit_and_status():
    """Deprecated compatibility check. Don't use search_submit or get_search_status.

    Start with POST /v2/search and async=true. Poll POST /v2/search with thread_id.
    """
    start_time = time.time()
    credits1 = await get_credits()
    first_submit_request = V2SearchRequest(
        query="software engineer",
        type="fast",
        limit=SEARCH_PAGE_SIZE,
    )
    generate_curl_command("search_submit", first_submit_request)
    logger.info("Submitting first search request: software engineer")
    submit_response = await AsyncPearchClient().search_submit(first_submit_request)
    task_id = submit_response.task_id
    thread_id = submit_response.thread_id
    assert submit_response.status == "pending"    
    status_response = None
    while time.time() - start_time < 180:
        generate_curl_command("get_search_status", {"task_id": task_id})
        status_response: V2SearchStatusResponse = await AsyncPearchClient().get_search_status(task_id)
        assert status_response.task_id == task_id
        assert status_response.status in ["pending", "running", "completed"]
        assert status_response.query == "software engineer"
        if status_response.status == "completed":
            # Get credits2 immediately after completion, before any other operations
            credits2 = await get_credits()
            actual_credits_used = credits1 - credits2
            # Validate that we didn't spend more credits than expected
            assert actual_credits_used == status_response.credits_used, f"Credits check failed: actual={actual_credits_used}, expected={status_response.credits_used}, credits1={credits1}, credits2={credits2}. Actual credits used should not exceed expected."
            # Now validate the credits calculation
            validate_credits(first_submit_request, status_response.result)
            break
        await asyncio.sleep(5)

    second_submit_request = V2SearchRequest(
        thread_id=thread_id,
        limit=2 * SEARCH_PAGE_SIZE,  # "show more"
    )
    generate_curl_command("search_submit", second_submit_request)
    logger.info("Requesting an additional page")
    submit_response = await AsyncPearchClient().search_submit(second_submit_request)
    task_id = submit_response.task_id
    assert submit_response.status == "pending"    
    while time.time() - start_time < 180:
        generate_curl_command("get_search_status", {"task_id": task_id})
        status_response = await AsyncPearchClient().get_search_status(task_id)
        assert status_response.status != "failed"
        if status_response.status == "completed":
            all_results = status_response.result.search_results
            new_results = all_results[SEARCH_PAGE_SIZE:]
            status_response.result.search_results = new_results
            validate_credits(first_submit_request, status_response.result)  # costs are the same as the first query
            status_response.result.search_results = all_results
            credits3 = await get_credits()
            assert credits2 - credits3 == status_response.credits_used, "Credits check failed"
            break
        await asyncio.sleep(5)

 

@pytest.mark.asyncio
async def test_async_search_v2():
    credits1 = await get_credits()
    first_request = V2SearchRequest(
        query="software engineer",
        type="fast",
        limit=SEARCH_PAGE_SIZE,
        async_=True,
    )
    generate_curl_command("search", first_request)
    response = await AsyncPearchClient().search(first_request)
    assert response.status == "pending", "Async submit did not return pending"
    assert response.thread_id

    check_results = V2SearchRequest(
        thread_id=response.thread_id,
    )

    while True:
        results = await AsyncPearchClient().search(check_results)
        if results.status == "Done":
            validate_credits(first_request, results)
            credits2 = await get_credits()
            assert credits1 - credits2 == results.credits_used_total, f"Credits charged {credits1 - credits2} <> credits used total {results.credits_used_total}"
            break
        await asyncio.sleep(5)

    # Narrowing the query on an existing thread is a follow-up, not pagination, and
    # enable_thread_followup_queries is off by default, so the API rejects it.
    followup_request = V2SearchRequest(
        thread_id=response.thread_id,
        query="in Seattle",
        type="fast",
        limit=SEARCH_PAGE_SIZE,
        async_=True,
    )
    generate_curl_command("search", followup_request)
    with pytest.raises(PearchValidationError):
        await AsyncPearchClient().search(followup_request)

    # Asking the same thread for a further page is pagination, which async accepts, and
    # billing stays cumulative across both runs of the thread.
    more_request = V2SearchRequest(
        thread_id=response.thread_id,
        offset=SEARCH_PAGE_SIZE,
        limit=SEARCH_PAGE_SIZE,
        async_=True,
    )
    generate_curl_command("search", more_request)
    more_response = await AsyncPearchClient().search(more_request)
    assert more_response.status == "pending", "Async pagination did not return pending"
    check_more = V2SearchRequest(thread_id=more_response.thread_id)
    while True:
        more_results = await AsyncPearchClient().search(check_more)
        if more_results.status == "Done":
            credits3 = await get_credits()
            assert credits1 - credits3 == more_results.credits_used_total, f"Credits charged {credits1 - credits3} <> credits used total {more_results.credits_used_total}"
            break
        await asyncio.sleep(5)


@pytest.mark.asyncio
async def test_filters():
    request = V2SearchRequest(
        query="software engineer",
        type="pro",
        limit=SEARCH_PAGE_SIZE,
        filter_out_no_emails=True,
        filter_out_no_phones=True,
        custom_filters=CustomFilters(
            locations=["United States"],
            languages=["English"],
            industries=["internet"],
            titles=["software engineer"],
            universities=["Stanford"],
            companies=["Google"],
            keywords=["software engineer"],
            min_linkedin_followers=1,
            max_linkedin_followers=1000,
            min_total_experience_years=1.5,
            max_total_experience_years=30.5,
            min_estimated_age=20,
            max_estimated_age=60,
            studied_at_top_universities=True,
            degrees=["bachelor"],
            specialization_categories=["Computer Science & IT", "Engineering"],
        ),
    )

    response = await AsyncPearchClient().search(request)
    assert len(response.search_results) == SEARCH_PAGE_SIZE
    assert all("United States" in str(result.profile.location) for result in response.search_results)
    assert all(result.profile.linkedin_slug for result in response.search_results)
    assert all(result.profile.has_emails and result.profile.has_phone_numbers for result in response.search_results)
    assert all("English" in (str(result.profile.languages) + str(result.profile.inferred_languages)) for result in response.search_results)
    assert all("Stanford" in str(result.profile) for result in response.search_results)
    assert all("Google" in str(result.profile) for result in response.search_results)
    assert all("Software Engineer" in str(result.profile) for result in response.search_results)
    assert all(result.profile.estimated_age >= 20 and result.profile.estimated_age <= 60 for result in response.search_results)
    assert all(result.profile.total_experience_years >= 1 and result.profile.total_experience_years <= 30 for result in response.search_results)
    assert all(result.profile.is_top_universities for result in response.search_results)
    assert all("bachelor" in str(result.profile.educations) for result in response.search_results)
    allowed_categories = {"Computer Science & IT", "Engineering"}
    assert all(
        any(edu.specialization_category in allowed_categories
            for edu in (result.profile.educations or []))
        for result in response.search_results
    )
    assert all(result.profile.followers_count >= 1 and result.profile.followers_count <= 1000 for result in response.search_results)


@pytest.mark.asyncio
async def test_v2_search_count():
    credits1 = await get_credits()
    request = V2SearchCountRequest(
        query="software engineers in the United States",
        stats=True,
    )
    generate_curl_command("search_count", request)
    response = await AsyncPearchClient().search_count(request)
    assert response.count >= 0
    assert response.uuid
    assert response.credits_used is not None
    assert response.credits_remaining is not None
    assert response.stats is not None
    assert response.stats.matched_profiles == response.count
    credits2 = await get_credits()
    assert credits1 - credits2 == response.credits_used, "Credits check failed"



@pytest.mark.asyncio
async def test_api_call_history():
    request = V1ApiCallHistoryRequest(limit=100)
    generate_curl_command("api_call_history", request)
    response = await AsyncPearchClient().api_call_history(request)
    assert response.api_call_history is not None
    assert len(response.api_call_history) > 0, "Expected some api call history"
    assert response.total_credits_used > 0, "Expected some total credits used"


@pytest.mark.asyncio
async def test_get_user():
    generate_curl_command("get_user", None)
    response: V1UserResponse = await AsyncPearchClient().get_user()
    assert response.user is not None
    assert response.user.email is not None
    assert response.user.api_key is not None
    assert response.credits_remaining is not None
    assert response.pricing is not None
    assert len(response.pricing) > 0
    assert all(pricing.id.endswith("_cost") for pricing in response.pricing)
    assert all(pricing.credits is not None for pricing in response.pricing)
    assert all(pricing.description is not None for pricing in response.pricing)


BASE_URL = os.getenv("PEARCH_API_URL") or "https://api.pearch.ai/"
API_KEY = os.getenv("PEARCH_API_KEY")
TEST_KEY = os.getenv("PEARCH_TEST_KEY")

 

@pytest.mark.asyncio
async def test_stream_langgraph_api():
    from langgraph_sdk import get_client    
    base_url = BASE_URL.rstrip("/")
    headers = {"Authorization": f"Bearer {API_KEY}"}
    if TEST_KEY:
        headers["X-Test-Secret"] = TEST_KEY
    client = get_client(url=base_url, headers=headers)
    thread_id = str(uuid.uuid4())
    assistant_id = "agent"
    input_data = {
        "messages": [
            {
                "type": "human",
                "content": "ml engineers in seattle"
            }
        ],
        "selected_profiles_list": None,
        "selected_company_slugs": None,
        "selected_full_profile_slug": None
    }
    config = {
        "recursion_limit": 100
    }
    chunks_received = []
    stream_mode = ["updates", "values", "custom"]
    generate_threads_runs_stream_curl(
        thread_id=thread_id,
        assistant_id=assistant_id,
        input_data=input_data,
        config=config,
        stream_mode=stream_mode,
        stream_resumable=True,
        on_disconnect="continue"
    )
    async for chunk in client.runs.stream(
        thread_id=thread_id,
        assistant_id=assistant_id,
        input=input_data,
        config=config,
        stream_mode=stream_mode,
        stream_resumable=True,
        on_disconnect="continue"
    ):
        chunks_received.append(chunk)
        logger.info(f"Chunk: {chunk}")
    assert len(chunks_received) > 0
