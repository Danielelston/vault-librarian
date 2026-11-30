# Proxmox 9.1 upgrade

Upgrade the cluster one node at a time:

1. Migrate VMs off the node.
2. `apt full-upgrade`, reboot.
3. Wait for Ceph to report `HEALTH_OK` before the next node.

Take a snapshot first, as in the backup rotation note.
