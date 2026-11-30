---
type: reference
area: homelab
status: active
tags: [proxmox]
created: 2025-02-12
---
# Proxmox cluster

Three mini PCs, 32 GB each, Ceph on the NVMe drives.

- Quorum survives one node down.
- VMs: Home Assistant, the reverse proxy, a build runner.
- Upgrades one node at a time; migrate VMs off first.
