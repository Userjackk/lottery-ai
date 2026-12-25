from ssq.db import next_draw_number


def test_next_draw_same_year():
    # 2026-12-27 是周日，下一期周二 12-29，同年序号 +1
    assert next_draw_number("2026150", "2026-12-27") == "2026151"


def test_next_draw_cross_year():
    # 2026-12-31 是周四，下一期周日 2027-01-03 → 新年第一期
    assert next_draw_number("2026151", "2026-12-31") == "2027001"


def test_next_draw_first_of_new_year():
    # 2027-01-03 是周日，下一期周二 01-05
    assert next_draw_number("2027001", "2027-01-03") == "2027002"


def test_next_draw_invalid_date_falls_back():
    assert next_draw_number("2026150", "") == "2026151"
