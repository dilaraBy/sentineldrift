"""Before/after aspect sentiment ranking around a detected change point."""


def compute_delta(df, change_point_idx: int, window: int = 30) -> dict:
    raise NotImplementedError


def rank_aspects(delta: dict) -> list[tuple]:
    raise NotImplementedError
