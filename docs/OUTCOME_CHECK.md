# Do ViaScope's signals match real graduate outcomes?

## Summary

- Earnings coverage: **39 distinct fields**, represented by **168 field/credential pairs**.
- School coverage: **1,199 school-program entries** in **235 institution/field groups** across **175 institutions**. Entries retain the source program rows; they are not counts of distinct credential names.
- Matched ViaScope signal rows: **202**. Multiple signal rows can match the same field/credential pair; this is not a count of distinct pairs.
- Spearman correlation with one-year earnings: **0.19** for the ViaScope score and **0.18** for projected job growth. These are descriptive associations, not causal effects or validation of individual recommendations.
- Source: College Scorecard's October 15, 2026 field-of-study archive. Privacy-suppressed earnings are excluded; earnings describe one year after completion, not lifetime outcomes.

Built 2026-12-27T19:52:52Z from https://ed-public-download.scorecard.network/downloads/Most-Recent-Cohorts-Field-of-Study_10152026.zip (Most-Recent-Cohorts-Field-of-Study.csv).

ViaScope signal rows with matching field and credential outcomes: **202** (includes repeated field/credential matches).

| Comparison | Spearman rank correlation |
|---|---|
| ViaScope score vs. median earnings one year out | 0.19 |
| Projected job growth vs. median earnings one year out | 0.18 |

Read these as descriptive checks across fields, not causal effects. One-year earnings favor fields with
fast entry into work and say little about long-run outcomes.

## Highest and lowest earnings among matched fields

| Field | Credential | ViaScope score | Median earnings, 1 year | Median debt |
|---|---|---|---|---|
| Business, Management, Marketing | First professional degree | 66 | $137,699 | $51,255 |
| Engineering | Graduate/Professional certificate (other) | 80 | $137,384 | $20,500 |
| Engineering | Graduate/Professional certificate (other) | 73 | $137,384 | $20,500 |
| Engineering | Graduate/Professional certificate (other) | 67 | $137,384 | $20,500 |
| Engineering | Graduate/Professional certificate (other) | 67 | $137,384 | $20,500 |
| Personal & Culinary Services | Award < Bachelor's | 65 | $23,940 | $7,917 |
| English Language & Literature | Associate's degree | 55 | $24,511 | $24,213 |
| Family & Consumer Sciences | Award < Bachelor's | 59 | $25,950 | $7,225 |
| Communication & Journalism | Award < Bachelor's | 53 | $27,538 | $9,500 |
| Parks, Recreation, Fitness | Award < Bachelor's | 61 | $27,894 | $6,333 |
