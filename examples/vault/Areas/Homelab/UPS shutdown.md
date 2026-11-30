---
type: how-to
area: homelab
tags: [power]
created: 2025-05-11
---
# UPS shutdown

The UPS talks to the NAS over USB; NUT on the NAS tells the cluster nodes.

- At 30% battery: nodes shut down VMs, then themselves.
- At 15%: the NAS shuts down.
- Tested by pulling the plug: took 6 minutes to reach 30%.
