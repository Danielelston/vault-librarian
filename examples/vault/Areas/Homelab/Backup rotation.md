---
type: ops
area: homelab
status: active
tags: [backup]
created: 2025-03-06
---
# Backup rotation

Keep 24 hourly, 7 daily, 4 weekly and 6 monthly snapshots.

- Nightly offsite copy of `documents` and `photos`, encrypted.
- Restore test on the first Sunday of the month: pick a random file, restore it, open it.
