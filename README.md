# Can the class network read OUR handwriting? 
# Team
Antoni, Maksymilian, Paulina

# Our question
A simple neural network trained on the sklearn digits dataset reads its digits
with about 97% accuracy. Does it also read digits that we write ourselves,
on paper, with a phone camera?

# Our hypothesis 
We expect the accuracy on our digits to be clearly lower, about 75-85%,
because our pens, paper and photos are different from the training data.
We also expect some digits (like 7 or 4) to be confused more often than others,
and the accuracy to be different for each of us.

## Data
Each of us writes the digits 0-9, ten times each, on plain paper
(one line per digit, 300 digits in total), using our normal pen.
We take a photo of each page, and Python finds and cuts out every digit
and makes it 8x8 pixels, the same format as the training data.

## Who did what
## Who did what
- Antoni: the question and hypothesis (README), the data plan, cleaning the photos into 8x8 digits (`tools.py`, `data/our_digits.csv`)
- **Maksymilian:** the model and the analysis (`model_part.py`: MLP, baseline, chi-square test, "train on two, test on the third"), the Keras CNN (`keras_part.ipynb`, `results/`)
- **Paulina:** the website (`app.py`, `requirements.txt`), "Try it yourself", "Is our result real?", deployment on Streamlit
- **All three:** writing and photographing our 100 digits each
