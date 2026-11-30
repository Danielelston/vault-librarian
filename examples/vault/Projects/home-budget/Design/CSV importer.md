---
type: design
project: home-budget
status: done
created: 2026-08-05
---
# CSV importer

Each bank exports a different CSV. One small parser per bank maps rows to:

```text
Txn(date, amount_pence, description, account)
```

Duplicates are dropped by (date, amount, description) per account.
