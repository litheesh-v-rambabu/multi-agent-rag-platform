---
category: general
---
# Automation rules

Automation rules run actions when a ticket matches conditions, for example assigning billing tickets to the billing team or sending a reminder when a ticket has waited 24 hours.

Rules are evaluated in order from top to bottom every time a ticket is created or updated. A rule can stop later rules from running with the **Stop processing** action.

Business plans allow 50 active rules and Enterprise allows 500. If a rule does not fire, open the ticket's event log to see which conditions failed. Rules that change a ticket more than 10 times in an hour are paused to prevent loops.
