
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. Load Dataset
# =====================================

df = pd.read_csv(
    r"IMDB Dataset.csv"
)

# Remove HTML tags
df['review'] = df['review'].str.replace(
    r'<br\s*/?>',
    ' ',
    regex=True
)

# Remove missing values
df = df.dropna(subset=['review', 'sentiment'])

X = df['review']
y = df['sentiment']

# =====================================
# 2. Split Dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=1,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# 3. Create Pipeline
# =====================================

pipe = Pipeline([
    (
        'tfidf',
        TfidfVectorizer()
    ),
    (
        'clf',
        LogisticRegression(
            solver='lbfgs',
            l1_ratio=0.0,
            random_state=1,
            max_iter=1000
        )
    )
])

# =====================================
# 4. Define Parameter Grid
# =====================================

param_grid = [
    {
        'tfidf__ngram_range': [(1, 1)],
        'tfidf__stop_words': [None],
        'tfidf__tokenizer': [str.split],
        'tfidf__token_pattern': [None],
        'tfidf__use_idf': [True],
        'tfidf__smooth_idf': [True],
        'tfidf__norm': ['l2'],

        'clf__alpha': [1.0, 0.1]
    },

    {
        'tfidf__ngram_range': [(1, 1)],
        'tfidf__stop_words': [None],
        'tfidf__tokenizer': [str.split],
        'tfidf__token_pattern': [None],
        'tfidf__use_idf': [False],
        'tfidf__smooth_idf': [False],
        'tfidf__norm': [None],

        'clf__alpha': [1.0, 0.1]
    }
]

# =====================================
# 5. Grid Search with Cross Validation
# =====================================

gs = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    verbose=2,
    n_jobs=1
)

print("\nStarting Grid Search...\n")

gs.fit(X_train, y_train)

# =====================================
# 6. Display Best Results
# =====================================

print("\n========== BEST RESULTS ==========")

print("\nBest Parameters:")
print(gs.best_params_)

print("\nBest Cross Validation Accuracy:")
print(gs.best_score_)

# =====================================
# 7. Test the Best Model
# =====================================

y_pred = gs.predict(X_test)

test_accuracy = accuracy_score(y_test, y_pred)

print("\n========== TEST RESULTS ==========")

print("\nTest Accuracy:")
print(test_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =====================================
# 8. Test with Custom Reviews
# =====================================

new_reviews = [
    "This movie was absolutely amazing and wonderful!",
    "This movie was terrible and boring.",
    "The acting was excellent and the story was fantastic.",
    "I hated this movie. It was a complete waste of time."
]

predictions = gs.predict(new_reviews)

print("\n========== CUSTOM PREDICTIONS ==========")

for review, prediction in zip(new_reviews, predictions):
    print("\nReview:", review)
    print("Sentiment:", prediction)
input=input("Promt: ")
print("Your idea is: ",gs.predict([input]))