"""LSTM Autoencoder for anomaly-based drift detection."""


def build_model(input_dim: int, hidden_dim: int = 64):
    raise NotImplementedError


def train(model, series, epochs: int = 50):
    raise NotImplementedError


def detect(model, series, threshold: float = None) -> list[int]:
    raise NotImplementedError
