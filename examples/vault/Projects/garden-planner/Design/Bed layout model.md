---
type: design
project: garden-planner
status: active
created: 2026-09-22
---
# Bed layout model

Each bed is a grid of 30 cm squares. A planting takes one or more squares for a date range.

```text
Bed(id, name, width_cm, length_cm, sun: full|part|shade)
Planting(bed_id, crop, squares[], sown, transplanted?, harvest_by)
```

Overlaps are allowed when one planting ends before the next starts (succession sowing).
