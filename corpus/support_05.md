---
category: technical
---
# API rate limits

The REST API allows 600 requests per minute per workspace on the Business plan and 2,000 per minute on Enterprise. Bulk endpoints count as one request per 100 records.

When you exceed the limit the API returns HTTP `429 Too Many Requests` with a `Retry-After` header in seconds. Clients should back off exponentially and retry after that interval rather than retrying immediately.

The response headers `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset` show your current budget. Use webhooks instead of polling to stay well under the limit. Enterprise customers can request a temporary limit increase for migrations.
