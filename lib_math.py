# TODO:
# sqrt
# log
# atan2
# sin
# cos


def sqrt_safe(value):
    if value < 0.0:
        return 0.0
    return value ** 0.5
