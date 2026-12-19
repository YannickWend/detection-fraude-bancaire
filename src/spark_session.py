"""SparkSession locale configuree de facon identique pour tous les scripts."""
import os
from pathlib import Path

from pyspark.sql import SparkSession


def get_spark(cores: str = "*", app: str = "bigdata-fraud", memory: str = "48g") -> SparkSession:
    tmp = Path.home() / "spark-tmp"
    tmp.mkdir(exist_ok=True)
    os.environ.setdefault("PYSPARK_PYTHON", os.sys.executable)
    return (SparkSession.builder.master(f"local[{cores}]").appName(app)
            .config("spark.driver.memory", memory)
            .config("spark.local.dir", str(tmp))
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "48")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())
