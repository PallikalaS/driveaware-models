import csv

file_path = "../results/system/classified_alerts.csv"

fps_values = []

with open(file_path, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        fps = row["fps"].strip()

        if fps:
            fps_values.append(float(fps))

if fps_values:
    average_fps = sum(fps_values) / len(fps_values)

    print("Average FPS")
    print("-----------")
    print(f"Average: {average_fps:.2f} FPS")
    print(f"Measurements: {len(fps_values)}")
else:
    print("No FPS measurements found.")