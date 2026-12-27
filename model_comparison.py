
import matplotlib.pyplot as plt

models = ["Logistic Regression", "Random Forest"]

accuracy = [80.55, 76.37]
precision = [66, 55]
recall = [56, 62]
f1_score = [60, 58]

x = range(len(models))
width = 0.2

plt.figure(figsize=(10, 6))

plt.bar(
    [i - 1.5 * width for i in x],
    accuracy,
    width,
    label="Accuracy"
)

plt.bar(
    [i - 0.5 * width for i in x],
    precision,
    width,
    label="Precision"
)

plt.bar(
    [i + 0.5 * width for i in x],
    recall,
    width,
    label="Recall"
)

plt.bar(
    [i + 1.5 * width for i in x],
    f1_score,
    width,
    label="F1 Score"
)

plt.xticks(list(x), models)
plt.ylabel("Score (%)")
plt.title("RetainAI - ML Model Performance Comparison")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig("model_comparison.png")
plt.show()
