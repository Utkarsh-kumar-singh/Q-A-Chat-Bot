from pathlib import Path

import pandas as pd
from tqdm import tqdm

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from app.utils.cleaner import clean_html

DATA_PATH = Path("data/python_questions.csv")


def create_document(row):

    title = str(row["Title"])

    body = clean_html(row["Body"])

    return {
        "id": str(row["Id"]),
        "score": row["Score"],
        "title": title,
        "content": f"""
Title:
{title}

Question:
{body}
"""
    }


def main():

    documents = []

    df = pd.read_csv(
        DATA_PATH,
        encoding="latin1",
        nrows=1000
    )

    for _, row in tqdm(df.iterrows(), total=len(df)):
        documents.append(
            create_document(row)
        )

    print(f"\nDocuments: {len(documents)}")

    print("\nSample:\n")

    print(documents[0]["content"][:1000])


if __name__ == "__main__":
    main()