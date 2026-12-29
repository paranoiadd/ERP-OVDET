"""Geometry-only branch selection shared by the input pipeline, model and timing audit."""
try:
    from .detail_policy import choose_detail, context_odds
    from .size_policy import choose_size
except ImportError:
    from detail_policy import choose_detail, context_odds
    from size_policy import choose_size


ADAPTIVE = {'combo_cap2':'double', 'combo_cap3':'triple', 'combo_ctx':'triple',
            'combo_tiles':'tiles', 'combo_mid2':'mid2', 'combo_odds':'triple'}
MIDDLE = {'tiles':'flat2', 'mid2':'double'}


def pick(width, height, adaptive):
    if adaptive in MIDDLE:
        return choose_detail(width, height, MIDDLE[adaptive])
    return choose_size(width, height, adaptive)


def detector_odds(model, coarse, detail):
    """Shift zero-based detector labels to the one-based context table, then restore."""
    first, second = coarse.copy(), detail.copy()
    first[:, 0] += 1
    second[:, 0] += 1
    calibrated = context_odds(model, first, second)
    calibrated[:, 0] -= 1
    return calibrated
