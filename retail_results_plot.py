
import matplotlib.pyplot as plt

seeds = [101, 102, 103, 104, 105]

ordinary = [0.791, 0.752, 0.791, 0.750, 0.776]
augmented = [0.806, 0.782, 0.810, 0.767, 0.775]

plt.figure(figsize=(7, 4))

plt.plot(seeds, ordinary, marker="o",
         label="Ordinary Hasse")
plt.plot(seeds, augmented, marker="s",
         label="Augmented Hasse")

plt.xlabel("Random seed")
plt.ylabel("ROC AUC")
plt.title("Missing-product prediction")
plt.xticks(seeds)
plt.ylim(0.70, 0.85)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("retail_auc_comparison.png", dpi=300)
plt.show()
