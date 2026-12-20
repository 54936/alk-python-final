"""app.py - our final project website. Topic 3: can the class network read OUR handwriting?

Run it on your computer with:   streamlit run app.py
The six sections are the six parts of the 10-minute presentation: we present from top to bottom.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from tools import load_data, read_one_digit

# ============================================================== settings
PIXELS = [f"p{i}" for i in range(64)]  # the 64 pixel columns, row by row
TEST_SIZE = 0.25                       # must match keras_part.ipynb and model_part.py
RANDOM_STATE = 0
HIDDEN_LAYERS = (64,)
EXPECTED_LOW, EXPECTED_HIGH = 0.75, 0.85  # hypothesis from README.md: 75-85%

# ============================================================== text that only the team can write
# Leave empty to show a yellow reminder on the page.
HYPOTHESIS_WRITTEN_ON = "19 Dec 2026"  # CHECK on GitHub: date of the first commit of README.md
PROBLEMS_FOUND = [
    "Shadows and uneven light: the paper is not the same colour everywhere in a phone photo. tools.py blurs the photo to get the paper colour in each place and only counts a pixel as ink if it is much darker than the paper around it.",
    "A 5 written in two strokes: its top line was found as an extra digit. tools.py makes the lines thicker and sticks small pieces to the nearest digit.",
    "Thin pen lines: the sklearn digits are thick, ours were thin. tools.py makes our lines thicker before shrinking to 8 x 8.",
]
KERAS_COMMENT = (
    "The Keras CNN read 82.0% of our digits right and the scikit-learn MLP 77.3%, so the CNN is better "
    "by about 5 percentage points (14 of our 300 digits). "
    "A CNN looks at small 3x3 patches of neighbouring pixels (edges and curves), so it copes better with "
    "digits that are a bit shifted or drawn differently; the MLP treats every pixel on its own. "
    "In the learning curve the validation loss goes down together with the training loss and does not go up, "
    "so the CNN is not overfitting. "
    "The gap to the 97% on the sklearn test digits is not overfitting either: it comes from a different kind of data "
    "(our pens, paper and photos). "
    "With only 300 digits from 3 people the difference between the CNN and the MLP is small, "
    "so we cannot be sure it is real."
)
SURPRISE = (
    "We expected 7s and 4s to be the biggest problem, so it surprised us that the most common mistake "
    "was actually reading a 3 as a 9 (8 times). It was also surprising how sensitive the network is: "
    "shifting a digit sideways by just 1 or 2 pixels in Section 5 can make it guess a completely different number."
)
AI_WRONG = (
    "When we first tried to run app.py, it crashed because the code assumed tools.py had a function called "
    "prepare_digit (ours is called read_one_digit) and forgot to exclude the 'place' column, trying to feed "
    "65 numbers into a model that only takes 64. We caught it when we tested the app locally and compared app.py with tools.py."
)
MORE_TIME = (
    "collect digits from many more people, all with the same pen; use a higher resolution than 8 × 8; "
    "train the network on our digits too (and on shifted copies of them)."
)

st.set_page_config(page_title="Can a network read our handwriting?", page_icon="✍️")


# ============================================================== data and model (cached)
@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def train_model():
    digits = load_digits()  # 1797 digits, 8 x 8 pixels, values 0-16
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    # Divide by 16 (-> 0-1) to match model_part.py and keras_part.ipynb
    model = MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS, max_iter=500, random_state=RANDOM_STATE
    ).fit(X_train / 16, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train / 16, y_train)
    return model, baseline, X_train, y_train, X_test, y_test


@st.cache_data
def other_writers_experiment(data):
    """Train on sklearn + two writers, test on the third writer."""
    model, _, X_train, y_train, _, _ = train_model()
    rows = []
    for writer in sorted(data["writer"].unique()):
        mine = data[data["writer"] == writer]
        others = data[data["writer"] != writer]
        X_more = np.vstack([X_train, others[PIXELS].to_numpy()]) / 16
        y_more = np.concatenate([y_train, others["digit"].to_numpy()])
        better_model = MLPClassifier(
            hidden_layer_sizes=HIDDEN_LAYERS, max_iter=500, random_state=RANDOM_STATE
        ).fit(X_more, y_more)

        X_mine = mine[PIXELS].to_numpy() / 16
        y_mine = mine["digit"].to_numpy()
        rows.append({
            "writer we test on": writer,
            "before": model.score(X_mine, y_mine),
            "after": better_model.score(X_mine, y_mine),
        })
    return pd.DataFrame(rows)


# ============================================================== small helpers
def draw_digit(ax, pixels, title=""):
    ax.imshow(np.asarray(pixels, dtype=float).reshape(8, 8), cmap="gray", vmin=0, vmax=16)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def percent_axis(ax):
    ax.set_ylim(0, 130)
    ax.set_yticks(range(0, 101, 20))


def shift_sideways(pixels, steps):
    moved = np.zeros_like(pixels)
    if steps > 0:
        moved[:, steps:] = pixels[:, :-steps]
    elif steps < 0:
        moved[:, :steps] = pixels[:, -steps:]
    else:
        moved = pixels.copy()
    return moved


def format_keras_score(value, metric):
    if str(metric).lower() == "accuracy":
        return f"{value:.1%}" if value <= 1 else f"{value:.1f}%"
    return f"{value:.2f}"


# ============================================================== load data and evaluate
data = get_data()
writers = sorted(data["writer"].unique())
model, baseline, X_train, y_train, X_test, y_test = train_model()

X_our = data[PIXELS].to_numpy() / 16
y_our = data["digit"].to_numpy()

ours = data[["digit", "writer"]].copy()
ours["read_as"] = model.predict(X_our)
ours["correct"] = ours["read_as"] == ours["digit"]

acc_sklearn = model.score(X_test / 16, y_test)
acc_ours = ours["correct"].mean()
base_sklearn = baseline.score(X_test / 16, y_test)
base_ours = baseline.score(X_our, y_our)

st.title("Can a neural network read our handwriting?")
st.caption(f"Final project · Introduction to Python and ML · Team: {', '.join(writers)}")

# ---------------------------------------------------------------- 1. the question
st.header("1️⃣ Our question")
st.markdown(f"""
**Question:** in class we trained a small neural network (an MLP) on {len(X_train) + len(X_test):,} handwritten digits.
It reads about **{acc_sklearn:.0%}** of the digits it has not seen before. Does it also read **our** handwriting?

**What we expected** (our hypothesis, written in the README on {HYPOTHESIS_WRITTEN_ON}, before we looked at any result):
it reads about **{EXPECTED_LOW:.0%}–{EXPECTED_HIGH:.0%}** of our digits right — clearly less than {acc_sklearn:.0%}.
""")

# ---------------------------------------------------------------- 2. our data
st.header("2️⃣ Our data")
per_writer = ours["writer"].value_counts().reindex(writers)
st.markdown(f"""
**Where it comes from:** we wrote it ourselves. Each of us wrote the digits 0–9 on paper, ten times each, and took one photo
of the sheet. Python cuts every digit out of the photo and changes it into the format the network knows:
an **8 × 8 picture** with numbers from **0** (empty) to **16** (full ink).

**{len(data)} digits** in total: {", ".join(f"{name} {count}" for name, count in per_writer.items())}.
Each row of the table is one digit: `p0` ... `p63` are its 64 pixels (row by row), `digit` is the digit we really wrote,
`writer` is who wrote it, and `place` is its position on the line.
""")
st.dataframe(data.head(10))

fig, axes = plt.subplots(1 + len(writers), 10, figsize=(10, 1.1 * (1 + len(writers))))
for col in range(10):
    draw_digit(axes[0, col], X_train[y_train == col][0], str(col))
    for row, writer in enumerate(writers, start=1):
        example = data[(data["writer"] == writer) & (data["digit"] == col)]
        if len(example):
            draw_digit(axes[row, col], example[PIXELS].iloc[0].to_numpy())
        else:
            axes[row, col].axis("off")
for row, name in enumerate(["sklearn"] + writers):
    axes[row, 0].text(-0.15, 0.5, name, transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=9)
st.caption("The same 8 × 8 format: the first row is the training data from sklearn, the other rows are our digits.")
show(fig)

st.markdown("**What we had to clean:**")
if PROBLEMS_FOUND:
    for problem in PROBLEMS_FOUND:
        st.markdown(f"- {problem}")
else:
    st.warning("✍️ Antoni: write 1–2 real problems you found in the photos (PROBLEMS_FOUND at the top of app.py).")

# ---------------------------------------------------------------- 3. what the data shows
st.header("3️⃣ What the data shows")
st.markdown(f"We gave all {len(data)} of our digits to the network and compared its answer with the digit we really wrote.")

who = st.selectbox("Whose digits do you want to see?", ["Everybody"] + writers)
subset = ours if who == "Everybody" else ours[ours["writer"] == who]

# Chart 1: Accuracy per digit
by_digit = subset.groupby("digit")["correct"].mean().reindex(range(10)) * 100
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(by_digit.index, by_digit.values, color="tab:blue")
ax.axhline(acc_sklearn * 100, color="tab:red", linestyle="--", label=f"{acc_sklearn:.0%} on sklearn's test digits")
ax.set_xticks(range(10))
percent_axis(ax)
ax.set_xlabel("the digit we wrote")
ax.set_ylabel("read right (%)")
ax.set_title(f"Accuracy per digit — {who}")
ax.legend(loc="upper center")
show(fig)

# Chart 2: Accuracy per writer
by_writer = ours.groupby("writer")["correct"].mean() * 100
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(by_writer.index, by_writer.values, color="tab:green")
ax.axhline(acc_sklearn * 100, color="tab:red", linestyle="--", label=f"{acc_sklearn:.0%} on sklearn's test digits")
percent_axis(ax)
ax.set_xlabel("writer")
ax.set_ylabel("read right (%)")
ax.set_title("Accuracy per writer")
ax.legend(loc="upper center")
show(fig)

# Chart 3: Confusion matrix
matrix = confusion_matrix(subset["digit"], subset["read_as"], labels=list(range(10)))
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(matrix, cmap="Blues")
for i in range(10):
    for j in range(10):
        if matrix[i, j]:
            ax.text(
                j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
            )
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel("what the network read")
ax.set_ylabel("the digit we wrote")
ax.set_title(f"Which digits get mixed up — {who}")
show(fig)

st.subheader("Some of the mistakes")
wrong = subset[~subset["correct"]]
if wrong.empty:
    st.success("No mistakes in this selection.")
else:
    picked = wrong.sample(min(len(wrong), 10), random_state=0)
    fig, axes = plt.subplots(1, len(picked), figsize=(1.3 * len(picked), 1.9), squeeze=False)
    for ax, (idx, row) in zip(axes[0], picked.iterrows()):
        draw_digit(ax, data.loc[idx, PIXELS].to_numpy(), f"{row['digit']} → {row['read_as']}\n{row['writer']}")
    st.caption(f"{len(picked)} of {len(wrong)} mistakes: the digit we wrote → what the network read.")
    show(fig)

st.subheader("Descriptive statistics")
st.markdown("**Accuracy per digit (%)** — mean, median, and spread over the ten digits:")
st.dataframe(by_digit.describe().round(1).to_frame("accuracy per digit (%)"))

ink_groups = {"sklearn (training)": pd.Series(X_train.sum(axis=1))}
for writer in writers:
    ink_groups[writer] = data.loc[data["writer"] == writer, PIXELS].sum(axis=1)
ink_table = pd.DataFrame(
    {name: [vals.mean(), vals.median(), vals.std()] for name, vals in ink_groups.items()},
    index=["mean", "median", "std"],
).T.round(0)
st.markdown("**Ink per picture** (sum of the 64 pixels) — a thicker pen or darker ink gives bigger numbers:")
st.dataframe(ink_table)

st.subheader("Are some digits really harder? (chi-square test)")
counts = pd.crosstab(ours["digit"], ours["correct"]).reindex(columns=[False, True], fill_value=0)
counts = counts[counts.sum(axis=1) > 0]
st.dataframe(counts.rename(columns={False: "read wrong", True: "read right"}))

if counts[False].sum() == 0 or counts[True].sum() == 0:
    st.info("The chi-square test needs at least one mistake and at least one correct digit.")
else:
    chi2, p_value, dof, expected = stats.chi2_contingency(counts.to_numpy())
    digit_acc = ours.groupby("digit")["correct"].mean()
    hardest, hardest_acc = digit_acc.idxmin(), digit_acc.min()
    p_text = "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"
    if p_value < 0.05:
        meaning = (
            f"The mistakes are **not** spread evenly: some digits are really harder than others "
            f"(the hardest is {hardest}, read right only {hardest_acc:.0%} of the time)."
        )
    else:
        meaning = (
            f"The differences between digits could be luck: we cannot say that some digits are harder "
            f"(the lowest is {hardest}, read right {hardest_acc:.0%} of the time)."
        )
    st.markdown(f"""
**H₀:** the chance of a mistake is the same for every digit 0–9.
χ² = {chi2:.1f}, {dof} degrees of freedom, p-value = **{p_text}**.
(p < 0.05 means: if H₀ were true, a result like ours would happen in less than 5 of 100 samples.)

{meaning}
""")
    if (expected < 5).any():
        st.caption("Careful: in some cells fewer than 5 mistakes are expected, so the p-value is only approximate.")

# ---------------------------------------------------------------- 4. our model
st.header("4️⃣ Our model")
st.markdown(f"""
**The model:** an MLP (a simple neural network from classes 9+10) with one hidden layer of {HIDDEN_LAYERS[0]} neurons.
It learned from {len(X_train):,} sklearn digits ({1 - TEST_SIZE:.0%}); {len(X_test):,} digits ({TEST_SIZE:.0%}) were kept
to test it (`test_size={TEST_SIZE}`, `random_state={RANDOM_STATE}`).
**The metric:** accuracy = the share of digits it reads right.
**The baseline:** a "model" that always guesses the most common digit.
""")
col1, col2 = st.columns(2)
col1.metric("MLP on sklearn's test digits", f"{acc_sklearn:.1%}")
col2.metric("Baseline on sklearn's test digits", f"{base_sklearn:.1%}")
col1, col2 = st.columns(2)
col1.metric("MLP on OUR digits", f"{acc_ours:.1%}")
col2.metric("Baseline on OUR digits", f"{base_ours:.1%}")

st.subheader("Can we make it better?")
st.markdown("We add the digits of two of us to the training data and test on the third person (every person is the third once).")
if len(writers) < 2:
    st.info("We need at least two writers for this experiment.")
else:
    experiment = other_writers_experiment(data)
    table = (experiment.set_index("writer we test on") * 100).round(1)
    st.dataframe(table.rename(columns={"before": "before (%)", "after": "after: + the other two writers (%)"}))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    pos = np.arange(len(table))
    ax.bar(pos - 0.2, table["before"], width=0.4, label="trained on sklearn only")
    ax.bar(pos + 0.2, table["after"], width=0.4, label="+ the other two writers")
    ax.set_xticks(pos)
    ax.set_xticklabels(table.index)
    percent_axis(ax)
    ax.set_ylabel("read right (%)")
    ax.set_title("Does seeing handwriting like ours help?")
    ax.legend(loc="upper center", ncol=2)
    show(fig)

    change = (experiment["after"] - experiment["before"]).mean() * 100
    st.markdown(f"On average the accuracy on the unseen writer changed by **{change:+.1f} percentage points**.")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")
curve_file = Path("results/keras_learning_curve.png")
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    lower_is_better = keras_results.get("lower_is_better", False)
    keras_score = keras_results["keras_score"]
    sklearn_score = keras_results["sklearn_score"]
    sklearn_name = keras_results["sklearn_model"]

    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", format_keras_score(keras_score, metric))
    col2.metric(f"{sklearn_name}: {metric}", format_keras_score(sklearn_score, metric))
    st.caption(
        f"Network: {keras_results.get('network', '?')} · {keras_results.get('epochs', '?')} epochs · "
        "trained in keras_part.ipynb"
    )

    if keras_score == sklearn_score:
        st.markdown(f"The Keras network and the {sklearn_name} are **equally good** on this number.")
    elif (keras_score < sklearn_score) == lower_is_better:
        st.markdown(f"The Keras network is **better** than the {sklearn_name}.")
    else:
        st.markdown(f"The Keras network is **not better** than the {sklearn_name}.")

    if curve_file.exists():
        st.image(str(curve_file))
        st.caption(
            "Dots = training loss, line = validation loss. If the line goes UP while the dots keep going down, "
            "the network is overfitting."
        )
    if KERAS_COMMENT:
        st.markdown(KERAS_COMMENT)
    else:
        st.warning("✍️ Maksymilian: say which one is better and why, and whether the curve shows overfitting (KERAS_COMMENT at the top of app.py).")
else:
    st.warning("No Keras results yet: run keras_part.ipynb to save results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself
st.header("5️⃣ Try it yourself")
source = st.radio(
    "What should the network read?",
    ["Upload a photo of one digit", "Pick one of our digits"],
    horizontal=True,
)

digit8 = None
real_digit = None

if source.startswith("Upload"):
    st.caption("Best photo: a dark pen on plain light paper, one digit, close up, no shadows.")
    upload = st.file_uploader("A photo of ONE digit", type=["png", "jpg", "jpeg"])
    if upload is not None:
        try:
            photo = Image.open(upload)
            raw_pixels = read_one_digit(photo)
        except Exception:
            st.error("We could not open or read this photo. Please upload a clear PNG or JPG of one digit.")
        else:
            if raw_pixels is None:
                st.error("We could not find any digit in this photo. Try a darker pen on plain white paper.")
            else:
                digit8 = np.asarray(raw_pixels, dtype=float).reshape(8, 8)
                st.image(photo, caption="Your uploaded photo", width=200)
else:
    col1, col2, col3 = st.columns(3)
    pick_writer = col1.selectbox("Writer", writers)
    real_digit = col2.selectbox("Digit", list(range(10)))
    pool = data[(data["writer"] == pick_writer) & (data["digit"] == real_digit)]
    if pool.empty:
        st.info("This writer has no such digit.")
    else:
        number = col3.slider("Which one?", 1, len(pool), 1) if len(pool) > 1 else 1
        digit8 = pool.iloc[number - 1][PIXELS].to_numpy(dtype=float).reshape(8, 8)

if digit8 is not None:
    probs = model.predict_proba(digit8.reshape(1, -1) / 16)[0]
    best = int(np.argmax(probs))

    st.subheader("What the network sees and says")
    col1, col2, col3 = st.columns(3)
    fig, ax = plt.subplots(figsize=(1.6, 1.6))
    draw_digit(ax, digit8)
    col1.pyplot(fig)
    plt.close(fig)
    col2.metric("The network reads", str(best))
    col3.metric("How sure it is", f"{probs[best]:.0%}")

    if real_digit is not None:
        st.markdown("✅ Correct." if best == real_digit else f"❌ Wrong: we wrote a **{real_digit}**.")
    st.caption("The probability the network gives to each digit:")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=[str(i) for i in range(10)]))

    with st.expander("What if the digit moved, or the pen were thinner or thicker?"):
        shift = st.slider("Move the digit sideways (pixels)", -3, 3, 0)
        ink_percent = st.slider("Amount of ink (%)", 50, 150, 100, step=10)
        changed = np.clip(shift_sideways(digit8, shift) * ink_percent / 100, 0, 16)
        changed_probs = model.predict_proba(changed.reshape(1, -1) / 16)[0]
        changed_best = int(np.argmax(changed_probs))

        col1, col2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(1.6, 1.6))
        draw_digit(ax, changed)
        col1.pyplot(fig)
        plt.close(fig)
        col2.metric(
            "Now the network reads",
            str(changed_best),
            delta=f"{changed_probs[changed_best]:.0%} sure",
            delta_color="off",
        )
        if changed_best == best:
            st.markdown(f"Still a **{best}**. This digit survives this change.")
        else:
            st.markdown(
                f"The network changed its mind: **{best} → {changed_best}**. The digit is the same for a human, "
                "but for the network it is a different set of 64 numbers."
            )

# ---------------------------------------------------------------- 6. is our result real?
st.header("6️⃣ Is our result real?")
n = len(ours)
margin = 1.96 * np.sqrt(acc_ours * (1 - acc_ours) / n)
if acc_ours < EXPECTED_LOW:
    versus = "less than"
elif acc_ours <= EXPECTED_HIGH:
    versus = "inside the range of"
else:
    versus = "more than"

mistakes = ours[~ours["correct"]].groupby(["digit", "read_as"]).size().sort_values(ascending=False)
if mistakes.empty:
    common_mistake = "We found no mistakes."
else:
    (true_digit, read_digit), how_often = mistakes.index[0], int(mistakes.iloc[0])
    common_mistake = f"Our most common mistake: a {true_digit} read as {read_digit} ({how_often} times)."

st.markdown(f"""
**What we found:** the network read **{acc_ours:.0%}** of our {n} digits right. That is {versus} what we expected
({EXPECTED_LOW:.0%}–{EXPECTED_HIGH:.0%}) and compared with {acc_sklearn:.0%} on sklearn's own test digits.
""")
st.markdown(f"""
- **Limitations of our data:** only {len(writers)} writers, each wrote {n // len(writers)} digits. Digits from one person look alike,
  so they are not {n} independent tests. A simple 95% interval is {max(acc_ours - margin, 0):.0%}–{min(acc_ours + margin, 1):.0%},
  and the real uncertainty is larger. We used different pens and paper. Our handwriting is not the handwriting of the
  training digits: those come from the test part of the UCI collection, written by only 13 people.
  We also chose the steps that cut out and shrink the photos ourselves; other choices would give other numbers.
- **Limitations of our model:** a small MLP on 8 × 8 pixels — at this size, details are gone. {common_mistake}
  The {acc_sklearn:.0%} on sklearn's test digits is also optimistic, because train and test digits come from the same 13 writers.
  We used one split (`random_state={RANDOM_STATE}`) and one training run: another split gives slightly different numbers.
""")

if SURPRISE:
    st.markdown(f"- **What surprised us:** {SURPRISE}")
else:
    st.warning("✍️ Write what surprised you (SURPRISE at the top of app.py) — after you have seen the results.")
if AI_WRONG:
    st.markdown(f"- **What the AI got wrong (and how we noticed):** {AI_WRONG}")
else:
    st.warning("✍️ Write one thing the AI got wrong and how you noticed (AI_WRONG at the top of app.py).")
st.markdown(f"- **With more time we would:** {MORE_TIME}")
