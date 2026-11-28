import numpy as np

from scipy.special import softmax

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB


WEIGHTS = {
    "svc": 0.7,
    "lr": 0.2,
    "nb": 0.1,
}


def fit_classical(texts, labels):

    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 6),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
    ])

    X = features.fit_transform(texts)

    print("TF-IDF features:", X.shape)

    models = {
        "svc": LinearSVC(
            C=0.20,
            class_weight="balanced",
            random_state=42,
        ),
        "lr": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
        "nb": ComplementNB(
            alpha=1.0,
        ),
    }

    for name, model in models.items():

        model.fit(X, labels)

        assert np.array_equal(
            model.classes_,
            [0, 1, 2],
        )

        print(f"{name}: trained")

    return {
        "features": features,
        "models": models,
        "weights": WEIGHTS.copy(),
    }


def predict_scores(bundle, texts):

    X = bundle["features"].transform(texts)

    models = bundle["models"]
    weights = bundle["weights"]

    svc_scores = softmax(
        models["svc"].decision_function(X),
        axis=1,
    )

    lr_scores = models["lr"].predict_proba(X)

    nb_scores = models["nb"].predict_proba(X)

    scores = (
        weights["svc"] * svc_scores
        + weights["lr"] * lr_scores
        + weights["nb"] * nb_scores
    )

    return scores


def predict(bundle, texts):

    scores = predict_scores(bundle, texts)

    return np.argmax(scores, axis=1)
