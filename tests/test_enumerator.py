"""Koreksi nama enumerator: bukan enumerator dialihkan ke co-enumerator, koreksi per _id."""
import pandas as pd

from ricd.teknis import nama_enumerator


def test_koreksi_enumerator():
    rt = pd.DataFrame({"_id": [904936679, 2, 3], "a_enumerator": ["Pak Aji", "Rizkia Putra F", " Hasna  Z"],
                       "a_coenumerator": ["-", "Clarence Gracya", None]})
    assert nama_enumerator(rt).tolist() == ["hasna", "clarence", "hasna"]
