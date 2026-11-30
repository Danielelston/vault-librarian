---
type: ops
project: garden-planner
status: active
created: 2026-10-20
---
# Deploying to the Pi

The app runs on the Raspberry Pi in the shed, behind the homelab's reverse proxy.

1. `git pull` on the Pi, then `docker compose up -d --build`.
2. Check `https://garden.home.example/health` returns `ok`.
3. Backups ride along with the homelab's nightly snapshots: [[Backup rotation]].
