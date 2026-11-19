import argparse
import json
import subprocess

import mlflow


def model_name() -> str:
    summary = json.loads(
        subprocess.run(
            ["databricks", "bundle", "summary", "-o", "json"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    )
    gold = summary["resources"]["schemas"]["gold"]
    return f"{gold['catalog_name']}.{gold['name']}.excess_return_quantiles"


def client() -> mlflow.MlflowClient:
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    return mlflow.MlflowClient()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    commit = sub.add_parser("commit")
    commit.add_argument("version")
    promote = sub.add_parser("promote")
    promote.add_argument("version")
    promote.add_argument("--alias", default="champion")
    promote.add_argument("--reason", required=True)
    args = parser.parse_args()

    name, mlflow_client = model_name(), client()
    if args.command == "commit":
        print(mlflow_client.get_model_version(name, args.version).tags["git_commit"])
    else:
        mlflow_client.set_registered_model_alias(name, args.alias, args.version)
        mlflow_client.set_model_version_tag(
            name, args.version, f"{args.alias}_reason", args.reason
        )
        print(f"{name}: alias {args.alias} -> version {args.version}")


if __name__ == "__main__":
    main()
