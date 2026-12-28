---
category: technical
---
# Export your data

Admins can export all workspace data from **Settings > Data > Export**. The export includes tickets, comments, users, custom fields and attachments as a ZIP of JSON and CSV files.

Exports are prepared in the background; large workspaces can take up to 24 hours. You receive an email with a download link that expires after seven days.

For incremental exports, use the API endpoint `GET /v2/tickets/export?since=` with a timestamp. Attachments larger than 50 MB are listed by URL instead of being included in the ZIP.
