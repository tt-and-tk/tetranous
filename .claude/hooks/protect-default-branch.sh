#!/usr/bin/env bash
# デフォルトブランチ上で，コミットを作るgitの下位コマンド(add・commit・merge・cherry-pick・revert・am)を実行しようとした場合に拒否する
set -euo pipefail

# 判定の途中で失敗した場合は，操作を止める
trap 'echo "protect-default-branch.sh: 判定に失敗したため，操作を止めました．" >&2; exit 2' ERR

input="$(cat)"
command="$(printf '%s' "$input" | jq -r '.tool_input.command // empty')"
cwd="$(printf '%s' "$input" | jq -r '.cwd // empty')"

# コマンドの中から，gitと下位コマンドの間のオプション(-C <path>・-c <name=value>・--で始まるもの)を読み飛ばして，
# 単語境界での部分一致で，対象の下位コマンドを探す．複合コマンド(&&・;・|で連結)の途中にあるものも探す
pattern='(^|[;&|`$(/]|[[:space:]])git(\.exe)?([[:space:]]+(-[Cc][[:space:]]+[^[:space:]]+|--[^[:space:]]+))*[[:space:]]+(add|commit|merge|cherry-pick|revert|am)([[:space:]]|$)'
if ! printf '%s' "$command" | grep -qE "$pattern"; then
  exit 0
fi

if [ -n "$cwd" ]; then
  cd "$cwd"
fi

current_branch="$(git branch --show-current 2>/dev/null || true)"

# デフォルトブランチは，手元に記録された名前を使い，記録が無ければmainとする
default_branch="$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##' || true)"
if [ -z "$default_branch" ]; then
  default_branch="main"
fi

if [ "$current_branch" = "$default_branch" ]; then
  jq -n --arg b "$default_branch" '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: "deny", permissionDecisionReason: "デフォルトブランチ(\($b))上で，コミットを作るgitの操作は禁止されています．issue用のブランチを作成してから実行してください．ブランチの作成とコミットは，別のコマンドに分けてください．"}}'
  exit 0
fi

exit 0
