---
category: account
---
# SSO login troubleshooting

Single sign-on (SSO) with SAML 2.0 or OpenID Connect is available on the Business and Enterprise plans.

The most common error is `SAML-403 audience mismatch`, which means the Entity ID configured in your identity provider (Okta, Azure AD, Google Workspace) does not match the one shown under **Settings > Security > SSO**. Copy the value exactly, including the trailing slash.

`SAML-410 clock skew` means the assertion is older than five minutes; check the time on your identity provider. If users see a redirect loop, clear cookies for the sign-in domain and confirm that just-in-time provisioning is enabled for new users.

Admins can always sign in with a password through the break-glass link while SSO is being fixed.
