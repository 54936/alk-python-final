"""model_part.py - Maksymilian's part: MLP, baseline, chi-square test, "train on two, test on one"."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def get_split():
    """The sklearn digits split into train and test. The SAME split is used in the notebook."""
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.25, random_state=0)
    return X_train / 16, X_test / 16, y_train, y_test          # pixels 0-16 -> 0-1 (the same in the notebook)


def get_our_digits():
    """Our digits from Antoni's csv: pixels X, real digits y, writer names."""
    table = pd.read_csv("data/our_digits.csv")
    X = table.drop(columns=["digit", "writer", "place"]).to_numpy() / 16        # pixels 0-16 -> 0-1
    return X, table["digit"].to_numpy(), table["writer"].to_numpy()


def train_mlp(X, y):
    """The network from class: an MLP."""
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=0).fit(X, y)


def train_baseline(X, y):
    """Baseline: always guesses the most common digit (about 10% right)."""
    return DummyClassifier(strategy="most_frequent").fit(X, y)


def chi_square(y_true, y_pred):
    """H0: every digit is read wrong equally often. Table: digit x (read right / read wrong)."""
    table = pd.crosstab(y_true, y_true != y_pred)
    chi2, p_value, _, _ = stats.chi2_contingency(table)
    return chi2, p_value


def train_on_two_test_on_third(X_train, y_train, X_our, y_our, writers):
    """For each writer: train on the sklearn digits + the other two writers, test on this writer."""
    rows = []
    for person in sorted(set(writers)):
        test = writers == person
        before = train_mlp(X_train, y_train)                                  # only sklearn digits
        X_more = np.vstack([X_train, X_our[~test]])                           # + the digits of the other two
        y_more = np.concatenate([y_train, y_our[~test]])
        after = train_mlp(X_more, y_more)
        rows.append([person, before.score(X_our[test], y_our[test]), after.score(X_our[test], y_our[test])])
    return pd.DataFrame(rows, columns=["test writer", "sklearn only", "sklearn + two writers"])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    X_our, y_our, writers = get_our_digits()
    mlp, baseline = train_mlp(X_train, y_train), train_baseline(X_train, y_train)
    print("baseline:", baseline.score(X_our, y_our))
    print("MLP, sklearn test:", mlp.score(X_test, y_test), " MLP, our digits:", mlp.score(X_our, y_our))
    print("chi-square (chi2, p):", chi_square(y_our, mlp.predict(X_our)))
    print(train_on_two_test_on_third(X_train, y_train, X_our, y_our, writers))
