import argparse
import json
from pathlib import Path

import requests

EXAMPLES = Path(__file__).resolve().parent.parent / "deploy" / "examples"
QUANTILES = ("q0.1", "q0.25", "q0.5", "q0.75", "q0.9")


def check_predict(url: str) -> None:
    payload = json.loads((EXAMPLES / "predict.json").read_text())
    response = requests.post(f"{url}/predict", json=payload, timeout=30)
    response.raise_for_status()
    body = response.json()
    for prediction in body["predictions"]:
        values = [prediction[q] for q in QUANTILES]
        assert values == sorted(values), f"quantiles not ordered: {prediction}"
        print(
            f"  {prediction['ticker']} {prediction['as_of']}: q10 {values[0]:+.3f}  "
            f"q50 {values[2]:+.3f}  q90 {values[4]:+.3f}"
        )
    model = body["model"]
    print(
        f"  served by {model['name']} v{model['version']} "
        f"(Unity Catalog v{model['uc_version']}) @{model['alias']}"
    )


def check_ask(url: str) -> None:
    payload = json.loads((EXAMPLES / "ask.json").read_text())
    response = requests.post(f"{url}/ask", json=payload, timeout=120)
    response.raise_for_status()
    body = response.json()
    assert body["answer"], "empty answer"
    answer = " ".join(body["answer"].split())
    print(f"  {answer[:300]}{'...' if len(answer) > 300 else ''}")
    print(
        f"  cited {body['cited']}, unknown {body['cited_unknown']}, "
        f"refusal {body['refusal']}"
    )
    print(
        f"  {body['model_id']}: {body['prompt_tokens']} in, "
        f"{body['completion_tokens']} out, {body['latency_s']}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="One /predict and one /ask")
    parser.add_argument("--ml", default="http://localhost:18000")
    parser.add_argument("--llm", default="http://localhost:18001")
    args = parser.parse_args()
    print("POST /predict (deploy/examples/predict.json)")
    check_predict(args.ml)
    print("POST /ask (deploy/examples/ask.json)")
    check_ask(args.llm)
    print("smoke passed")


if __name__ == "__main__":
    main()
