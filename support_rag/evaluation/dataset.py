"""Labelled evaluation questions for the sample corpus: each has the article(s) that answer it.
About half are paraphrased so they share few words with the article; the rest use exact terms
or error codes."""
from __future__ import annotations

EVAL_SET: list[dict] = [
    # exact terms and error codes
    {"q": "How do I reset my password?", "relevant": ["support_01"]},
    {"q": "AUTH-401 on the password reset page", "relevant": ["support_01"]},
    {"q": "Where can I download invoices as PDF?", "relevant": ["support_02"]},
    {"q": "SAML-403 audience mismatch when signing in with Okta", "relevant": ["support_04"]},
    {"q": "SAML-410 clock skew error", "relevant": ["support_04"]},
    {"q": "API returns 429 Too Many Requests", "relevant": ["support_05"]},
    {"q": "What are the X-RateLimit headers?", "relevant": ["support_05"]},
    {"q": "How do I export all workspace data?", "relevant": ["support_06"]},
    {"q": "How do I enable two-factor authentication?", "relevant": ["support_07"]},
    {"q": "How do I downgrade my subscription plan?", "relevant": ["support_08"]},
    {"q": "Desktop app crashes on startup after update", "relevant": ["support_10"]},
    {"q": "Dashboard loading is slow", "relevant": ["support_11"]},
    {"q": "UPLOAD-413 payload too large", "relevant": ["support_17"]},
    {"q": "MDM-12 device not compliant on the mobile app", "relevant": ["support_18"]},
    {"q": "Webhook deliveries failing and retries", "relevant": ["support_19"]},
    {"q": "AUTH-423 account locked", "relevant": ["support_20"]},
    {"q": "INT-401 token revoked for the Jira integration", "relevant": ["support_23"]},
    {"q": "How many custom fields can a workspace have?", "relevant": ["support_24"]},
    {"q": "Automation rule did not fire", "relevant": ["support_25"]},
    {"q": "Session timeout settings", "relevant": ["support_28"]},
    {"q": "Change the billing contact email", "relevant": ["support_29"]},
    {"q": "Where is the status page for incidents?", "relevant": ["support_30"]},
    # paraphrased
    {"q": "I was billed twice this month, will I get the money back?", "relevant": ["support_03", "support_14"]},
    {"q": "Can I get my money back on a yearly subscription?", "relevant": ["support_03"]},
    {"q": "Our company tax number needs to be on the bills", "relevant": ["support_02"]},
    {"q": "My phone is gone and I can't pass the second sign-in step", "relevant": ["support_07"]},
    {"q": "How do I add a colleague to our team?", "relevant": ["support_12"]},
    {"q": "I want to permanently remove our workspace", "relevant": ["support_13"]},
    {"q": "Our card expired and payments are failing", "relevant": ["support_14"]},
    {"q": "How fast will you respond to an outage affecting everyone?", "relevant": ["support_15", "support_30"]},
    {"q": "A ticket I created a minute ago doesn't show up when I look for it", "relevant": ["support_16"]},
    {"q": "What is the biggest attachment I can add to a ticket?", "relevant": ["support_17"]},
    {"q": "The iPhone app keeps sending me back to the login screen", "relevant": ["support_18"]},
    {"q": "How do I check that a webhook request really came from you?", "relevant": ["support_19"]},
    {"q": "I typed the wrong password too many times and now I can't get in", "relevant": ["support_20"]},
    {"q": "How long do you keep backups of deleted tickets?", "relevant": ["support_21"]},
    {"q": "A customer asked us to erase everything we hold about them", "relevant": ["support_22"]},
    {"q": "Connect our Slack workspace so urgent tickets get posted", "relevant": ["support_23"]},
    {"q": "Can articles in the help center go live at a set time?", "relevant": ["support_26"]},
    {"q": "Can I use the product in Spanish?", "relevant": ["support_27"]},
    {"q": "I keep getting logged out of the website", "relevant": ["support_28"]},
    {"q": "Do you announce planned maintenance in advance?", "relevant": ["support_30"]},
]

# Questions the knowledge base cannot answer: the workflow should hand these to a human.
OUT_OF_SCOPE: list[str] = [
    "What's the weather in Paris tomorrow?",
    "Write me a poem about autumn leaves",
    "Who won the football match last night?",
    "Recommend a recipe for chocolate cake",
    "What is the capital of Australia?",
]
