---
area: homelab
tags: [storage]
created: 2025-03-04
---
# NAS layout

Two pools on the NAS:

- `tank`: 4 × 8 TB, RAIDZ2. Datasets: `media`, `photos`, `backups`, `documents`.
- `fast`: 2 × 1 TB SSD mirror, for VM disks and databases.

Snapshots hourly on `documents` and `photos`, daily elsewhere. See [[Backup rotation]].
