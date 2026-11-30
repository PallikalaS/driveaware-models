import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../results/system/matched_events.csv")
missed = df[df["detected"].astype(str).str.lower() == "false"]

# Exclude events that were not run or were suppressed by design.
missed = missed[~missed["failed_stage"].isin(["not_run", "suppressed"])]

counts = missed["failed_stage"].fillna("unknown").value_counts()

counts = counts.rename(index={"suppressed": "by design"})

plt.figure(figsize=(8, 5))
counts.plot(kind="bar")

plt.title("Failure Sources for Missed Events")
plt.xlabel("Failure Source")
plt.ylabel("Number of Events")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig("../results/system/failure_sources.png", dpi=300)
plt.show()