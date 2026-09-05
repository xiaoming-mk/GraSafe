import math


def test_requested_size_protocol():
    sizes = [500, 1000, 1500, 2000, 2500]
    poison = [math.floor(size * 0.10) for size in sizes]
    assert poison == [50, 100, 150, 200, 250]
    assert [size - count for size, count in zip(sizes, poison)] == [
        450,
        900,
        1350,
        1800,
        2250,
    ]
