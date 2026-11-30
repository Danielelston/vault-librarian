---
type: reference
area: homelab
tags: [network]
created: 2025-03-01
---
# Network layout

| VLAN | Use | Subnet |
|---|---|---|
| 10 | trusted devices | 10.0.10.0/24 |
| 20 | servers | 10.0.20.0/24 |
| 30 | IoT, no internet | 10.0.30.0/24 |
| 40 | guests | 10.0.40.0/24 |

The router does inter-VLAN firewalling; IoT can reach Home Assistant only.
