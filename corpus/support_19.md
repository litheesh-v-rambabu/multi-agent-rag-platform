---
category: technical
---
# Webhook failures

Webhooks send an HTTP POST to your endpoint for each subscribed event. Your endpoint must answer with a 2xx status within 10 seconds.

Failed deliveries are retried with exponential backoff for up to 24 hours: after 1 minute, 5 minutes, 30 minutes, and then hourly. After 24 hours of failures the webhook is disabled and the admin is emailed.

Every request is signed with an `X-Signature-256` header (HMAC-SHA256 of the body with your webhook secret); verify it before trusting the payload. The delivery log under **Settings > Integrations > Webhooks** shows the status code and response body of the last 100 attempts.
