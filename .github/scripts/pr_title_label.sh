#!/usr/bin/env bash
# Print the GitHub label for the [Label] prefix of a PR title.
#
# Usage: pr_title_label.sh "<PR title>"
#   Prints the label and exits 0. Without a [Label] prefix, or with an
#   unknown one, prints the reason to stderr and exits 1.
#
# .github/workflows/pr-label.yml runs it to check the title of each PR, and
# .github/workflows/pr-label-apply.yml runs it to add the label.
# Matching is case-insensitive.
#
# Supported prefixes -> label:
#   [BE]                                -> BE
#   [BugFix], [Fix]                     -> bug
#   [Feature]                           -> Feature
#   [Doc], [Docs], [Documentation]      -> documentation
#   [Refactor], [Refactoring]           -> Refactor
#   [CI]                                -> CI
#   [Test], [Tests]                     -> Test
#   [Compile]                           -> Compile
#   [Performance], [Perf]               -> Performance
#   [Deprecation], [Deprecated]         -> Deprecation
#   [Setup]                             -> setup
#   [Distributed], [Dist], [DTensor]    -> Distributed
#   [Benchmark], [Benchmarks], [Bench]  -> Benchmarks
#   [Typing], [Type]                    -> Typing
#   [BC-breaking], [BC]                 -> BC-breaking
#   [Formatting], [Format]              -> Formatting
#   [Quality]                           -> Quality
#   [Release]                           -> release
#   [Versioning]                        -> versioning
set -euo pipefail

title="${1-}"

if [[ ! "$title" =~ ^\[([^\]]+)\] ]]; then
  echo "PR title must start with a label prefix in brackets (e.g., \`[BugFix]\`)." >&2
  exit 1
fi
prefix="${BASH_REMATCH[1]}"

case "${prefix,,}" in
  be)                         echo "BE" ;;
  bugfix|fix|bug)             echo "bug" ;;
  feature|features)           echo "Feature" ;;
  doc|docs|documentation)     echo "documentation" ;;
  refactor|refactoring)       echo "Refactor" ;;
  ci)                         echo "CI" ;;
  test|tests)                 echo "Test" ;;
  compile)                    echo "Compile" ;;
  performance|perf)           echo "Performance" ;;
  deprecation|deprecated)     echo "Deprecation" ;;
  setup)                      echo "setup" ;;
  distributed|dist|dtensor)   echo "Distributed" ;;
  benchmark|benchmarks|bench) echo "Benchmarks" ;;
  typing|type)                echo "Typing" ;;
  bc-breaking|bc)             echo "BC-breaking" ;;
  formatting|format)          echo "Formatting" ;;
  quality)                    echo "Quality" ;;
  release)                    echo "release" ;;
  versioning)                 echo "versioning" ;;
  *)
    echo "Unknown or invalid prefix \`[$prefix]\`." >&2
    exit 1
    ;;
esac
