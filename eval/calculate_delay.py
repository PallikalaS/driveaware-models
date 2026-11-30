import csv
from collections import defaultdict

file_path = "../results/system/matched_events.csv"

delays = defaultdict(list)

with open(file_path, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["detected"].strip().lower() == "true":
            delay = row["delay_s"].strip()

            if delay:
                behavior = row["event_type"]
                delays[behavior].append(float(delay))

print("Average detection delay per behavior")
print("------------------------------------")

for behavior in sorted(delays):
    values = delays[behavior]
    average = sum(values) / len(values)

    print(f"{behavior}: {average:.2f} seconds ({len(values)} detections)")