import glob
import pandas as pd
import json
import re
import shutil
from pathlib import Path

from ..projects import ChildProject
from ..annotations import AnnotationManager, ANNOTATIONS, RAW
from .pipeline import Pipeline


class AnonymizationPipeline(Pipeline):
    """Anonymize a set of its annotations (`input_set`) and saves it as `output_set`."""

    DEFAULT_REPLACEMENTS = {
        "PrimaryChild": {"DOB": "1000-01-01"},
        "ITS": {
            "fileName": "new_filename_1001",
            "timeCreated": [{"replace_value": "1000-01-01"}, {"only_time": True}],
        },
        "TransferTime": {
            "UTCTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
            "LocalTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
        },
        "ChildInfo": {"dob": "1000-01-01"},
        "Child": {"DOB": "1000-01-01", "EnrollDate": "1000-01-01", "id": "A999"},
        "Bar": {
            "startClockTime": [{"replace_value": "1000-01-01"}, {"only_time": True}]
        },
        "BarSummary": {
            "leftBoundaryClockTime": [
                {"replace_value": "1000-01-01"},
                {"only_time": True},
            ],
            "rightBoundaryClockTime": [
                {"replace_value": "1000-01-01"},
                {"only_time": True},
            ],
        },
        "Recording": {
            "startClockTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
            "endClockTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
        },
        "FiveMinuteSection": {
            "startClockTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
            "endClockTime": [{"replace_value": "1000-01-01"}, {"only_time": True}],
        },
        "Item": {"timeStamp": [{"replace_value": "1000-01-01"}, {"only_time": True}]},
        "ProcessingJob": {
            "logfile": "exec10001010T100010Z_job00000001-10001010_101010_100100.upl.log"
        },
        "ResourceSnapshot": {
            "timelocal": [{"replace_value": "1000-01-01"}, {"only_time": True}],
            "timegmt": [{"replace_value": "1000-01-01"}, {"only_time": True}],
        },
    }

    def run(
        self,
        path: str,
        input_set: str,
        output_set: str,
        replacements_json_dict: str = "",
        **kwargs,
    ):
        """Anonymize a set of its annotations (`input_set`) and saves it as `output_set`."""

        if input_set == output_set:
            raise Exception("input_set and output_set should not be equal")

        project = ChildProject(path)
        project.read()

        replacements = self.DEFAULT_REPLACEMENTS
        if replacements_json_dict:
            replacements = json.load(open(replacements_json_dict, "r"))

        input_set_path = project.path / ANNOTATIONS / input_set / RAW
        output_set_path = project.path / ANNOTATIONS / output_set / RAW

        if output_set_path.exists():
            raise Exception("destination {} already exists".format(output_set_path))

        its_files = [f for f in input_set_path.rglob("*") if f.is_file()]
        for its in its_files:
            inFile = its
            outFile = output_set_path / its.relative_to(input_set_path)
            outFile.parent.mkdir(parents=True, exist_ok=True)

            with open(inFile, "r") as inF:
                with open(outFile, "w") as outF:
                    for line in inF:
                        for node in replacements.keys():
                            if re.search(
                                r"<{}\b".format(node), line
                            ):  # word boundary is important here
                                for name, value in replacements[node].items():
                                    print(value)
                                    print(isinstance(value, list))
                                    if isinstance(value, list):
                                        if value[1]["only_time"] is True:
                                            line = re.sub(
                                                r'{}="[0-9\-]*'.format(name),
                                                r'{}="{}'.format(
                                                    name, value[0]["replace_value"]
                                                ),
                                                line,
                                            )
                                            continue
                                        else:
                                            line = re.sub(
                                                r'{}="[a-zA-Z0-9_.:\-]*"'.format(name),
                                                r'{}="{}"'.format(
                                                    name, value[0]["replace_value"]
                                                ),
                                                line,
                                            )
                                    else:
                                        line = re.sub(
                                            r'{}="[a-zA-Z0-9_.:\-]*"'.format(name),
                                            r'{}="{}"'.format(name, value),
                                            line,
                                        )
                        outF.write(line)

    @staticmethod
    def setup_parser(parser):
        """Add the arguments of the anonymization pipeline to a parser.

        :param parser: parser of the command
        :type parser: argparse.ArgumentParser
        """
        parser.add_argument("path", help="project path")
        parser.add_argument("--input-set", help="input annotation set", required=True)
        parser.add_argument("--output-set", help="output annotation set", required=True)
        parser.add_argument(
            "--replacements-json-dict",
            help="path to the replacements configuration (json dict)",
            required=False,
            default="",
        )
