---
type: design
project: home-budget
status: draft
created: 2026-09-01
---
# Rules engine

Rules are ordered regexes on the description, with an optional amount range.

- `TESCO|SAINSBURY` → groceries
- `TFL|TRAINLINE` → transport
- amount > 500 and `LANDLORD` → rent
