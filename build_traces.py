import json
from collections import defaultdict

INPUT_FILE = "filtered_logs.json"
OUTPUT_FILE = "execution_traces.txt"

traces = defaultdict(list)

with open(INPUT_FILE, "r") as f:
    for line in f:
        event = json.loads(line)

        pid = event.get("pid")
        api = event.get("api_name")
        ts = event.get("timestamp")

        if pid and api and ts:
            traces[pid].append((ts, api))

with open(OUTPUT_FILE, "w") as out:
    for pid, events in traces.items():
        # sort by timestamp
        events.sort(key=lambda x: x[0])

        api_sequence = [api for _, api in events]

        if len(api_sequence) > 0:
            out.write(" ".join(api_sequence) + "\n")

print("[+] Execution traces generated:", len(traces))
