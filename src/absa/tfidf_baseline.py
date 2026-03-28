"""TF-IDF + Logistic Regression baseline for aspect-sentiment classification."""


def build_pipeline():
    raise NotImplementedError


def train(X_train, y_train):
    raise NotImplementedError


def evaluate(model, X_test, y_test) -> dict:
    raise NotImplementedError
