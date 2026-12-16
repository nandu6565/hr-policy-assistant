"""CLI: classify one question and print the label, e.g. python -m app.classification "hi"."""
import argparse   # parse the question from the command line

from app.classification import classify_query   # the classifier under test


def main() -> None:
    """Parse the question, classify it, and print the label and reason."""
    parser = argparse.ArgumentParser(description="Classify a question before retrieval.")
    parser.add_argument("question", help="the message to classify (quote it in PowerShell)")
    args = parser.parse_args()

    result = classify_query(args.question)        # run the rules
    print(f"type={result.query_type.value}  reason={result.reason}")   # e.g. type=policy  reason=...


if __name__ == "__main__":   # run only when executed as `python -m app.classification`
    main()