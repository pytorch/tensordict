# Flaky Test Report - 2026-12-30

## Summary

- **Confirmed flaky test families**: 1
- **Affected parameterized cases**: 1
- **Newly confirmed**: 1
- **Resolved since previous report**: 0
- **Total tests analyzed**: 86520
- **CI runs analyzed**: 30

---

## Flaky Tests

| Test | Environments | Confirmed revisions | Failures | Last failed |
|------|--------------|---------------------|----------|-------------|
| `...eric.TestGeneric::test_consolidate_return_early_source_reuse[padding-False-4]` **NEW** | test-linux.yml / test-results-cpu-3.14t | [`f081ba9`](https://github.com/pytorch/tensordict/actions/runs/52463450673) | 1/31 | 2026-12-29 |


### Newly Flaky

- `test.tensordict.test_generic.TestGeneric::test_consolidate_return_early_source_reuse[padding-False-4]`

---

## Configuration

- Required evidence: fail and pass on the same commit and CI environment
- Active failure window: 14 days

---

*Generated at 2026-12-30T06:19:58.646097+00:00*