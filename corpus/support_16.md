---
category: technical
---
# Search not finding results

Search indexes new tickets and articles within about two minutes. If a recent item is missing, wait a few minutes and search again.

Search matches whole words by default. Use quotes for an exact phrase, a trailing asterisk for prefix matches (`invoic*`), and filters such as `status:open` or `assignee:me` to narrow results.

Archived tickets are excluded unless you add `include:archived`. If an older item still cannot be found, an admin can rebuild the search index from **Settings > Data > Reindex**, which takes up to an hour for large workspaces.
