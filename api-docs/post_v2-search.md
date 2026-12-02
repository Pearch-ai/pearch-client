## Exclude profiles with a saved blacklist

Pass `docid_blacklist_id` to exclude profiles already in a saved blacklist. For example, use a list of people you have already contacted. [Create a blacklist](/reference/post_v2-search-blacklists) and [append profiles](/reference/post_v2-search-blacklists-id-append).

Set `append_results_to_blacklist` to `true` on a new search to add the returned profiles to the same list in the background.

```json
{
  "query": "Software engineers with Python experience in Germany",
  "docid_blacklist_id": "49a0d484-dd84-4b5d-a0c3-229122858dab",
  "append_results_to_blacklist": true
}
```

The search response can arrive before the background append finishes. If the next search must exclude those profiles immediately, call [Append profiles](/reference/post_v2-search-blacklists-id-append) with the returned profile IDs and wait for it to succeed.

## Search by coordinates and radius

In Fast search, you can specify a center and radius directly in `search_requirements`. Include the latitude, longitude, and distance unit in the requirement text, and set `must_have` to `true` when the location is mandatory.

For example, find software engineers within 10 miles of the specified coordinates in San Francisco:

```json
{
  "type": "fast",
  "limit": 5,
  "search_requirements": [
    {
      "search_requirement": "Currently works as a software engineer",
      "must_have": true
    },
    {
      "search_requirement": "Located within 10 miles of latitude 37.7749, longitude -122.4194",
      "must_have": true
    }
  ]
}
```

For a structured geographic filter, pass the same center and radius in `custom_filters.location_coordinates`:

```json
{
  "type": "fast",
  "limit": 5,
  "search_requirements": [
    {
      "search_requirement": "Currently works as a software engineer",
      "must_have": true
    }
  ],
  "custom_filters": {
    "location_coordinates": [
      {"lat": 37.7749, "lng": -122.4194, "radius_miles": 10}
    ]
  }
}
```

`radius_miles` is measured in miles and must be greater than 0 and at most 500. Multiple areas in `location_coordinates` are combined with OR. Different custom-filter fields are combined with AND: adding `locations: ["San Francisco"]` restricts results to the intersection of that location and the radius area. Leave out the city filter when you want the full radius, including nearby places outside the city.

Geographic filtering uses the location recorded for each profile, which may represent a city or region rather than a precise address.

<Cards columns={2}>
  <Card title="PRICING" href="https://pearch.ai/pricing" icon="fa-money-bill" target="_blank">
    CHECK HOW OUR CREDIT SYSTEM WORKS
  </Card>

  <Card title="KNOWLEDGE BASE" href="https://pearch.ai/articles" icon="fa-book" target="_blank">
    Insights and Research from PEARCH AI team
  </Card>
</Cards>
<BookDemoButton href="https://calendly.com/all_pearch/15-min-intro" label="Book a demo" sublabel="15 minutes • Calendly" size="lg" fullWidth={false} align="center" />
