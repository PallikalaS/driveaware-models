import csv
from collections import defaultdict

file_path = "../results/system/classified_alerts.csv"

total_alerts = defaultdict(int)
matched_alerts = defaultdict(int)

with open(file_path, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        behavior = row["event_type"]
        total_alerts[behavior] += 1

        if row["matched"].strip().lower() == "true":
            matched_alerts[behavior] += 1

print("Precision per behavior")
print("----------------------")

for behavior in sorted(total_alerts):
    total = total_alerts[behavior]
    matched = matched_alerts[behavior]
    precision = (matched / total) * 100

    print(
        f"{behavior}: {matched}/{total} = {precision:.1f}%"
    )