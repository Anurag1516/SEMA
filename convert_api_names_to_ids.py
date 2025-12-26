from api_index import API_INDEX

INPUT_FILE = "execution_traces.txt"
OUTPUT_FILE = "1000_calls.txt"

# Reverse map: API name -> API ID
NAME_TO_ID = {v: k for k, v in API_INDEX.items()}

with open(INPUT_FILE, "r") as fin, open(OUTPUT_FILE, "w") as fout:
    for line in fin:
        api_names = line.strip().split()

        api_ids = [
            str(NAME_TO_ID[name])
            for name in api_names
            if name in NAME_TO_ID
        ]

        if api_ids:
            fout.write(" ".join(api_ids) + "\n")

print("[+] API name → ID conversion completed")
