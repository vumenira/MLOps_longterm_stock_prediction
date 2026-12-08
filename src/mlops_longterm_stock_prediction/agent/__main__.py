import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlops_longterm_stock_prediction.agent.cli import main

sys.exit(main())
