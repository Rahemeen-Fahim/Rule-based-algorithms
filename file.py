
# food allergen detection - final comparison and graph code
# keep this file in the same folder as allergies_10k.csv
# required libraries: pandas, scikit-learn and matplotlib

import pandas as pd
import ast
import re
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

# 1. create a folder to store the results

output_folder = Path("allergen_results")
output_folder.mkdir(exist_ok=True)

# 2. load the dataset

df = pd.read_csv("allergies_10k.csv")

print("Original records:", len(df))

# 3. convert the allergen values into lists

df["allergens"] = df["allergens"].apply(ast.literal_eval)


# 4. separate records with uncertain labels

def has_uncertain_label(labels):
    return any("**" in label for label in labels)


uncertain_mask = df["allergens"].apply(has_uncertain_label)

# store uncertain records separately
uncertain_df = df[uncertain_mask].copy()

# keep only records with confirmed labels
clean_df = df[~uncertain_mask].copy()

print("Uncertain records excluded:", len(uncertain_df))
print("Confirmed records remaining:", len(clean_df))


# 5. standardise the allergen labels

def standardise_labels(labels):
    updated_labels = []

    for label in labels:
        label = label.strip().lower()

        # use sulphites as the standard label
        if label == "sulphur dioxide":
            label = "sulphites"

        # remove duplicate labels
        if label not in updated_labels:
            updated_labels.append(label)

    return updated_labels


clean_df["allergens"] = clean_df["allergens"].apply(standardise_labels)


# 6. count the confirmed allergen occurrences

allergen_counts = (
    clean_df["allergens"]
    .explode()
    .dropna()
    .value_counts()
)

print("\nConfirmed allergen distribution:")
print(allergen_counts)


# 7. select the allergen categories for evaluation

target_categories = [
    "dairy",
    "wheat",
    "gluten",
    "soybeans",
    "eggs",
    "tree nuts",
    "peanuts",
    "sesame",
    "mustard",
    "sulphites",
    "celery",
    "fish",
    "shellfish",
    "lactose"
]

# include categories with at least 20 confirmed occurrences
target_categories = [
    allergen
    for allergen in target_categories
    if allergen_counts.get(allergen, 0) >= 20
]

print("\nFinal target categories:")
print(target_categories)

if not target_categories:
    raise ValueError("No target allergen categories met the 20-record threshold.")


# 8. create the reference label matrix

# each allergen is represented by a separate binary column
Y = pd.DataFrame(
    0,
    index=clean_df.index,
    columns=target_categories,
    dtype=int
)

for index, labels in clean_df["allergens"].items():
    for label in labels:
        if label in target_categories:
            Y.loc[index, label] = 1

# prepare the ingredient descriptions for the algorithms
X = clean_df["ingredient"].fillna("").astype(str)


# 9. define the allergen dictionary

# the dictionary contains ingredient terms used to identify each allergen
allergen_terms = {
    "dairy": [
        "milk", "whey", "casein", "caseinate", "cheese",
        "butter", "cream", "yogurt", "yoghurt", "ghee",
        "buttermilk", "milk powder", "milk solids"
    ],

    "eggs": [
        "egg", "eggs", "egg white", "egg yolk",
        "albumin", "ovalbumin"
    ],

    "fish": [
        "fish", "salmon", "tuna", "cod", "anchovy",
        "sardine", "mackerel", "trout", "haddock"
    ],

    "shellfish": [
        "shellfish", "shrimp", "prawn", "crab", "lobster",
        "crayfish", "scallop", "clam", "oyster", "mussel"
    ],

    "tree nuts": [
        "almond", "almonds", "walnut", "walnuts",
        "cashew", "cashews", "pecan", "pistachio",
        "hazelnut", "macadamia", "brazil nut", "pine nut"
    ],

    "peanuts": [
        "peanut", "peanuts", "groundnut"
    ],

    "wheat": [
        "wheat", "wheat flour", "whole wheat", "durum wheat",
        "semolina", "spelt", "farina", "bulgur"
    ],

    "soybeans": [
        "soy", "soybean", "soybeans", "soya", "soy flour",
        "soy protein", "soy lecithin", "tofu", "tempeh",
        "edamame", "miso"
    ],

    "sesame": [
        "sesame", "sesame seed", "sesame seeds",
        "sesame oil", "tahini", "benne", "gingelly"
    ],

    "gluten": [
        "gluten", "barley", "rye", "triticale", "malt"
    ],

    "mustard": [
        "mustard", "mustard seed", "mustard flour",
        "mustard powder"
    ],

    "sulphites": [
        "sulphite", "sulphites", "sulfite", "sulfites",
        "sulphur dioxide", "sulfur dioxide",
        "sodium metabisulfite", "potassium metabisulfite",
        "sodium bisulfite", "sodium sulfite"
    ],

    "celery": [
        "celery", "celery seed", "celery powder",
        "celery extract", "celeriac"
    ],

    "lactose": [
        "lactose"
    ]
}

# keep only the categories selected for evaluation
allergen_terms = {
    allergen: terms
    for allergen, terms in allergen_terms.items()
    if allergen in target_categories
}

# use the same text preparation method for all three algorithms
class AllergenMatcher:

    def __init__(self, allergen_terms):
        self.allergen_terms = allergen_terms

    def prepare_text(self, ingredient):

        if isinstance(ingredient, str):
            ingredient = ingredient.lower().strip()
            ingredient = ingredient.replace("-", " ")
            ingredient = re.sub(r"\s+", " ", ingredient)
            return ingredient

        else:
            return ""


# algorithm 1: substring matching
class SubstringMatching(AllergenMatcher):

    def detect(self, ingredient):

        predictions = []
        ingredient = self.prepare_text(ingredient)

        if ingredient == "":
            return predictions

        for allergen, terms in self.allergen_terms.items():

            found = False

            for term in terms:

                if term.lower() in ingredient:
                    found = True

                else:
                    found = False

                if found:
                    break

            if found:
                predictions.append(allergen)

            else:
                continue

        return predictions


# algorithm 2: whole-word matching
class WholeWordMatching(AllergenMatcher):

    def detect(self, ingredient):

        predictions = []
        ingredient = self.prepare_text(ingredient)

        if ingredient == "":
            return predictions

        for allergen, terms in self.allergen_terms.items():

            found = False

            for term in terms:

                term = term.lower().strip()

                if len(term.split()) == 1:

                    pattern = r"\b" + re.escape(term) + r"s?\b"

                else:

                    pattern = (
                        r"(?<!\w)"
                        + re.escape(term)
                        + r"(?!\w)"
                    )

                if re.search(pattern, ingredient):
                    found = True

                else:
                    found = False

                if found:
                    break

            if found:
                predictions.append(allergen)

            else:
                continue

        return predictions


# algorithm 3: exact ingredient matching
class ExactIngredientMatching(AllergenMatcher):

    def detect(self, ingredient):

        predictions = []
        ingredient = self.prepare_text(ingredient)

        if ingredient == "":
            return predictions

        # split the description into individual ingredient components
        components = re.split(r"[,;:/(){}\[\]]", ingredient)

        cleaned_components = []

        for component in components:

            component = component.strip().strip(" .-")

            if component != "":
                cleaned_components.append(component)

            else:
                continue

        for allergen, terms in self.allergen_terms.items():

            found = False

            for component in cleaned_components:

                if component in terms:
                    found = True

                else:
                    found = False

                if found:
                    break

            if found:
                predictions.append(allergen)

            else:
                continue

        return predictions


# create an instance of each algorithm
algorithm_objects = {

    "Algorithm 1 - Substring Matching":
        SubstringMatching(allergen_terms),

    "Algorithm 2 - Whole-Word Matching":
        WholeWordMatching(allergen_terms),

    "Algorithm 3 - Exact Ingredient Matching":
        ExactIngredientMatching(allergen_terms)
}


# apply each algorithm to the ingredient descriptions
predictions = {}

for algorithm_name, algorithm in algorithm_objects.items():

    predictions[algorithm_name] = X.apply(algorithm.detect)

    print(algorithm_name, "completed successfully.")


# convert the predicted labels into binary matrices
prediction_matrices = {}

for algorithm_name, results in predictions.items():

    prediction_matrix = pd.DataFrame(
        0,
        index=clean_df.index,
        columns=target_categories,
        dtype=int
    )

    for index, labels in results.items():

        for label in labels:

            if label in target_categories:
                prediction_matrix.loc[index, label] = 1

            else:
                continue

    prediction_matrices[algorithm_name] = prediction_matrix


print("\nAll three algorithms have been executed successfully.")

# 15. convert predictions into binary matrices

prediction_matrices = {}

for algorithm_name, results in predictions.items():

    prediction_matrix = pd.DataFrame(
        0,
        index=clean_df.index,
        columns=target_categories,
        dtype=int
    )

    for index, labels in results.items():
        for label in labels:
            if label in target_categories:
                prediction_matrix.loc[index, label] = 1

    prediction_matrices[algorithm_name] = prediction_matrix


# 16. calculate the performance metrics

evaluation_results = []

for algorithm_name, prediction_matrix in prediction_matrices.items():

    y_true = Y.values
    y_pred = prediction_matrix.values

    # calculate subset accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # calculate macro-averaged precision, recall and F1-score
    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    # calculate MCC for each category and find the average
    mcc_scores = []

    for allergen in target_categories:
        actual = Y[allergen]
        predicted = prediction_matrix[allergen]

        mcc = matthews_corrcoef(actual, predicted)
        mcc_scores.append(mcc)

    macro_mcc = sum(mcc_scores) / len(mcc_scores)

    evaluation_results.append({
        "Algorithm": algorithm_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "MCC": macro_mcc
    })


results_df = pd.DataFrame(evaluation_results)


# 17. display the performance comparison

print("\n==========================================")
print("ALGORITHM PERFORMANCE COMPARISON")
print("==========================================")

print(results_df.round(4).to_string(index=False))


# 18. graph 1: compare accuracy, precision, recall and F1-score

main_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

main_plot = results_df.set_index("Algorithm")[main_metrics]

ax = main_plot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

ax.set_title("Performace measures")
ax.set_xlabel("")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", labelrotation=0)
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Evaluation metric")

plt.tight_layout()
plt.savefig(
    output_folder / "graph_1_main_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# 19. graph 2: compare the MCC scores

mcc_plot = results_df.set_index("Algorithm")[["MCC"]]

ax = mcc_plot.plot(
    kind="bar",
    figsize=(8, 5),
    width=0.6,
    legend=False
)

ax.set_title("Matthews Correlation Coefficient (MCC) Comparison")
ax.set_xlabel("")
ax.set_ylabel("MCC score")
ax.set_ylim(-1, 1)
ax.axhline(0, linewidth=0.8)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    output_folder / "graph_3_mcc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# 20. display all three confusion matrices on one page

# combine the results across all selected allergen categories
algorithm_names = list(prediction_matrices.keys())
confusion_matrices = {}

# calculate the confusion matrix for each algorithm
for algorithm_name, prediction_matrix in prediction_matrices.items():

    y_true_flat = Y.values.ravel()
    y_pred_flat = prediction_matrix.values.ravel()

    cm = confusion_matrix(
        y_true_flat,
        y_pred_flat,
        labels=[0, 1]
    )

    confusion_matrices[algorithm_name] = cm


# close any previously opened figures
plt.close("all")

# arrange the three matrices side by side
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

maximum_count = max(
    cm.max() for cm in confusion_matrices.values()
)

for ax, algorithm_name in zip(axes, algorithm_names):

    cm = confusion_matrices[algorithm_name]

    image = ax.imshow(
        cm,
        vmin=0,
        vmax=maximum_count,
        cmap="Blues"
    )

    ax.set_title(algorithm_name, fontsize=13, fontweight="bold")

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Negative", "Positive"])

    ax.set_aspect("equal")

    # show the values inside each matrix
    for row in range(2):
        for column in range(2):

            ax.text(
                column,
                row,
                str(cm[row, column]),
                ha="center",
                va="center",
                fontsize=11,
                color="black"
            )

fig.suptitle(
    "Confusion Matrices",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output_folder / "graph_2_three_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 21. save the results

# display the confusion matrix values for each algorithm
for algorithm_name, cm in confusion_matrices.items():

    print(f"\n{algorithm_name} - Confusion Matrix")

    print("True Negative (TN):", cm[0, 0])
    print("False Positive (FP):", cm[0, 1])
    print("False Negative (FN):", cm[1, 0])
    print("True Positive (TP):", cm[1, 1])

# save the dataset containing confirmed allergen labels
final_df = pd.concat(
    [
        X.rename("ingredient"),
        Y
    ],
    axis=1
)

final_df.to_csv(
    output_folder / "cleaned_allergen_dataset.csv",
    index=False
)

# save the records that were excluded due to uncertain labels
uncertain_df.to_csv(
    output_folder / "uncertain_allergen_records.csv",
    index=False
)

# save the performance results for all three algorithms
results_df.to_csv(
    output_folder / "algorithm_performance_results.csv",
    index=False
)

# save the predictions made by each algorithm
output_df = pd.DataFrame({
    "ingredient": X,
    "actual_allergens": clean_df["allergens"].apply(
        lambda labels: ", ".join(labels)
    )
})

for algorithm_name, results in predictions.items():
    output_df[algorithm_name] = results.apply(
        lambda labels: ", ".join(labels)
    )

output_df.to_csv(
    output_folder / "algorithm_predictions.csv",
    index=False
)
