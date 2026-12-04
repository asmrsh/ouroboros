#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    printf 'Usage: bash experiments/train_native_terminal.bash OUTPUT [PORT]\n' >&2
    exit 2
fi
state=$1
port=${2:-18769}
if [[ -e "$state" || -L "$state" ]]; then
    printf 'Choose a new checkpoint path: %s\n' "$state" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
binary="$root/build/ouroboros"
base="http://127.0.0.1:$port/v1"
if curl -sS --max-time 1 -o /dev/null "$base/models" 2>/dev/null; then
    printf 'The training port is already in use: %s\n' "$port" >&2
    exit 2
fi

"$binary" --gens 80 --seed 42 --state "$state" > /dev/null
"$binary" --serve-only --serve "$port" --state "$state" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for attempt in {1..30}; do
    kill -0 "$server_pid"
    if curl -fsS --max-time 1 -o /dev/null "$base/models" 2>/dev/null; then
        break
    fi
    sleep 0.1
done
curl -fsS --max-time 2 -o /dev/null "$base/models"

post() {
    jq -cn --arg input "$1" '{input: $input}' |
        curl -fsS --max-time 3 -H 'Content-Type: application/json' --data-binary @- "$base/responses"
}
for pass in {1..32}; do
    while IFS=$'\t' read -r action prompt; do
        post "teach:external $prompt=>$action" |
            jq -e '.output[0].content[0].text == "Learned online via gradient update."' > /dev/null
    done < "$root/experiments/native_terminal_curriculum.tsv"
done
post stop | jq -e '.status == "completed"' > /dev/null
wait "$server_pid"
trap - EXIT
