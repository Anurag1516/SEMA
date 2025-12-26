from collections import Counter

API_LIMIT = 100
api_counter = Counter()

with open("1000_calls.txt", "r") as f:
    for line in f:
        line = line.replace(",", " ").strip()
        try:
            apis = [int(x) for x in line.split()]
            api_counter.update(set(apis))  # use set to avoid dominance by loops
        except:
            pass

top_apis = api_counter.most_common(API_LIMIT)

for api_id, count in top_apis:
    print(api_id, count)
