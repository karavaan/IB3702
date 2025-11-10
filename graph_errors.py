"""Quick plotting script for NMF per-iteration errors (masked vs full).

Reads the CSV produced by `frobenius.py` (columns: iteration, masked_error, full_error)
and generates a convergence plot comparing: 
	* Masked Frobenius error (ignores unknown/zero entries)
	* Full Frobenius error (all entries)
"""

import matplotlib.pyplot as plt  # plotting

try:
	import pandas as pd  # convenient CSV handling
	df = pd.read_csv("nmf_errors.csv")
	iterations = df["iteration"].to_list()
	masked = df["masked_error"].to_list()
	full = df["full_error"].to_list()
except ImportError:
	# Fallback: standard library csv reader
	import csv
	iterations, masked, full = [], [], []
	with open("nmf_errors.csv", newline="") as f:
		reader = csv.DictReader(f)
		for row in reader:
			iterations.append(int(row["iteration"]))
			masked.append(float(row["masked_error"]))
			full.append(float(row["full_error"]))

plt.figure(figsize=(7, 4))
plt.plot(iterations, masked, marker='o', markersize=3, linewidth=1, label='Masked Error')
plt.plot(iterations, full, marker='s', markersize=3, linewidth=1, label='Full Error')
plt.xlabel("Iteration")
plt.ylabel("Frobenius Error")
plt.title("NMF Convergence (Masked vs Full)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()