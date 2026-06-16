from bs4 import BeautifulSoup
import pandas as pd


def clean_html(text: str) -> str:
    if pd.isna(text):
        return ""

    return BeautifulSoup(
        str(text),
        "html.parser"
    ).get_text(
        separator=" ",
        strip=True
    )