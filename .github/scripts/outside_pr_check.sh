#!/usr/bin/env bash
# Close open pull requests from outside the maintainers that are for no issue
# labeled `actionable`, as CONTRIBUTING.md ("Before you open a pull request")
# says.
#
# A pull request stays open if any of these holds:
#   - its author is a bot, or has write access to the repository;
#   - it closes an issue labeled `actionable` (with a closing keyword or a
#     manual link), or its description says "Part of #N" for one;
#   - it carries the `actionable` label itself, which a maintainer adds to let
#     in a pull request that has no such issue;
#   - it was opened before SINCE, when this rule took effect.
#
# It only reads the pull requests through the API, and never checks out or runs
# their code. It closes nothing that it could not check.
#
# env:
#   REPO      owner/name
#   GH_TOKEN  a token that can comment on pull requests and close them
#   DRY_RUN   "false" to close; anything else only prints what it would close
set -euo pipefail

SINCE="${SINCE:-2026-12-30T00:00:00Z}"

message="This pull request was closed without a review, because it is not for an issue labeled \`actionable\`. See [Before you open a pull request](https://github.com/$REPO/blob/main/CONTRIBUTING.md#before-you-open-a-pull-request).

If it is for an issue labeled \`actionable\`, open a new pull request that says \`Closes #N\` for that issue.

If you hit a bug in your own use of tensordict, please open an issue with a minimal script that reproduces it."

# The issues come second, so that a label added in between counts.
prs=$(gh pr list --repo "$REPO" --state open --limit 1000 \
    --json number,author,body,createdAt,labels,closingIssuesReferences)
actionable=$(gh issue list --repo "$REPO" --state all --label actionable --limit 1000 \
    --json number --jq 'map(.number)')

unlinked=$(jq -r --arg repo "$REPO" --arg since "$SINCE" --argjson actionable "$actionable" '
    .[]
    | select(.createdAt >= $since and (.author.is_bot | not))
    | select(any(.labels[]; .name == "actionable") | not)
    | [
        (.closingIssuesReferences[]
            | select(.url | startswith("https://github.com/\($repo)/issues/")) | .number),
        (.body | scan("\\bpart of (?:\($repo))?#([0-9]+)"; "i") | .[0] | tonumber)
      ] as $linked
    | select(any($linked[]; IN($actionable[])) | not)
    | "\(.number) \(.author.login)"
' <<< "$prs")

while read -r number login; do
    [[ -n "$number" ]] || continue
    # "write" covers the maintain role, and "read" the triage role.
    if ! permission=$(gh api "repos/$REPO/collaborators/$login/permission" --jq .permission); then
        echo "::warning::Could not read the access of $login, so #$number stays open"
        continue
    fi
    if [[ "$permission" == admin || "$permission" == write ]]; then
        continue
    fi
    if [[ "${DRY_RUN:-}" == false ]]; then
        gh pr close "$number" --repo "$REPO" --comment "$message"
    else
        echo "Would close #$number by $login"
    fi
done <<< "$unlinked"
