import sys
import datetime
from contextlib import contextmanager
from functools import partial
import io
import logging
import numpy as np
import os
import pandas as pd
import re
import shutil
from pydantic import (
    StringConstraints,
    BaseModel,
    NonNegativeInt,
    PositiveInt,
    create_model,
    ValidationError,
)
from pandantic import Pandantic, Optional as Poptional
from typing import Union, List, Tuple, Optional, Annotated, Iterable, Dict

if sys.version_info[0] == 3 and sys.version_info[1] >= 11:
    from typing import Self
else:
    from typing_extensions import Self
from pathlib import Path

from .tables import (
    IndexTable,
    IndexColumn,
    is_boolean,
    assert_dataframe,
    assert_columns_presence,
)
from .utils import get_audio_duration

RAW_RECORDINGS = Path("recordings/raw")
CONVERTED_RECORDINGS = Path("recordings/converted")
STANDARD_SAMPLE_RATE = 16000
STANDARD_PROFILE = Path(
    "standard"
)  # profile that is expected to contain the standardized audios (16kHz). The existence and sampling rates of this profile are checked when <validating this profile> or <validating without profile and the raw recordings are not 16kHz>.
DOCUMENTATION = Path("docs")
EXTRA = Path("extra")

METADATA_FOLDER = Path("metadata")
CHILDREN_CSV = Path("children.csv")
RECORDINGS_CSV = Path("recordings.csv")

# index of annotations, managed by the AnnotationManager (annotations.py), read here only to check references
ANNOTATIONS_INDEX = METADATA_FOLDER / "annotations.csv"
# column of the dataframe given to ChildProject.add_recordings that holds the path to the file to add
SRC_PATH_COLUMN = "src_path"
INDEX_EDIT_MODES = ("remove", "discard")

# Create a logger for the module (file)
logger_project = logging.getLogger(__name__)
# messages are propagated to the higher level logger (ChildProject), used in cmdline.py
logger_project.propagate = True


class AnnexedFileError(PermissionError):
    """Raised when a file that must be modified or deleted is annexed (locked) content of the dataset."""


def _to_list(values) -> List[str]:
    """Turn a single value or a collection of values into a list of strings.

    :param values: a value (str, int...), or a list, tuple, set, pd.Series or pd.Index of values
    :return: the values as a list of strings
    :rtype: List[str]
    """
    if values is None:
        return []
    if not isinstance(
        values, (list, tuple, set, frozenset, pd.Series, pd.Index, np.ndarray)
    ):
        values = [values]
    return [v.as_posix() if isinstance(v, Path) else str(v) for v in values]


def _check_not_annexed(paths: Iterable[Path], action: str = "modified"):
    """Stop before anything is changed if some of the files are annexed content (symlinks of git-annex/datalad).

    :param paths: files that are going to be modified or deleted
    :type paths: Iterable[Path]
    :param action: what is going to happen to the files, used in the error message
    :type action: str
    :raises AnnexedFileError: if any of the files is a symlink
    """
    annexed = sorted({str(p) for p in paths if Path(p).is_symlink()})
    if annexed:
        raise AnnexedFileError(
            f"the following files need to be {action} but are annexed (locked) content of the dataset: "
            f"{annexed}. Unlock them first (e.g. `datalad unlock <file>`) and retry, nothing was changed."
        )


def _check_index_paths(paths: Iterable[Path]):
    """Make sure the index files that are going to be written can be written.

    :param paths: index files
    :type paths: Iterable[Path]
    :raises AnnexedFileError: if an index file is annexed content
    :raises PermissionError: if an index file is not writable
    """
    paths = list(paths)
    _check_not_annexed(paths, "written")
    not_writable = [
        str(p) for p in paths if Path(p).exists() and not os.access(p, os.W_OK)
    ]
    if not_writable:
        raise PermissionError(
            f"the following index files are not writable: {not_writable}, nothing was changed."
        )


@contextmanager
def _rollback_indexes(paths: Iterable[Path]):
    """Save the content of index files and restore it if anything fails inside the context.
    Only index files are restored, files moved or deleted inside the context are not.

    :param paths: index files that may be written inside the context
    :type paths: Iterable[Path]
    """
    saved = {}
    for p in paths:
        p = Path(p)
        if p not in saved:
            saved[p] = p.read_bytes() if p.exists() else None
    try:
        yield
    except BaseException:
        for p, content in saved.items():
            try:
                if content is None:
                    if p.exists():
                        p.unlink()
                else:
                    p.write_bytes(content)
            except Exception as e:
                logger_project.error(
                    "could not restore the index %s after a failure: %s", p, e
                )
        logger_project.error(
            "the operation failed, the indexes %s were restored to their previous state",
            [str(p) for p in saved],
        )
        raise


def _delete_files(paths: Iterable[Path]) -> List[Path]:
    """Delete files, reporting failures without stopping.

    :param paths: files to delete
    :type paths: Iterable[Path]
    :return: files that could not be deleted
    :rtype: List[Path]
    """
    failed = []
    for p in paths:
        p = Path(p)
        try:
            p.unlink()
        except FileNotFoundError:
            logger_project.warning("could not delete %s, it does not exist", p)
        except OSError as e:
            failed.append(p)
            logger_project.error("could not delete %s: %s", p, e)
    if failed:
        logger_project.error(
            "%d file(s) could not be deleted, the indexes were updated anyway: %s",
            len(failed),
            [str(p) for p in failed],
        )
    return failed


def _write_index(df: pd.DataFrame, path: Path):
    """Write an index dataframe whose index follows the lines of the csv file.

    :param df: index to write
    :type df: pd.DataFrame
    :param path: csv file
    :type path: Path
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.sort_index().to_csv(path, index=False)


def _resolve_location(path: Path) -> Path:
    """absolute path of the location itself: symlinks of the parent folders are resolved but not the last
    component, so an annexed file (symlink into .git/annex) is still located where its link is"""
    path = Path(os.path.normpath(Path(path).absolute()))
    return path.parent.resolve() / path.name


def _filename_from_source(src_path: Path, depth: int) -> str:
    """Build the recording_filename of a file to add, keeping `depth` levels of parent folders of the source.

    :param src_path: path to the file on the system
    :type src_path: Path
    :param depth: number of parent folders to keep (0 puts the recording at the root of the raw recordings)
    :type depth: int
    :return: recording_filename as a posix path
    :rtype: str
    """
    if depth < 0:
        raise ValueError(f"depth must be positive or 0, got {depth}")
    src_path = Path(src_path)
    folders = src_path.absolute().parts[1:-1]
    if depth > len(folders):
        raise ValueError(
            f"cannot keep {depth} parent folder(s) of {src_path}, it only has {len(folders)}"
        )
    kept = folders[len(folders) - depth :] if depth else ()
    return Path(*kept, src_path.name).as_posix()


class ChildProject:
    """ChildProject instance
    This class is a representation of a ChildProject dataset

    Constructor parameters:

    :param path: path to the root of the dataset.
    :type path: str
    :param enforce_dtypes: enforce dtypes on children/recordings dataframes, defaults to True
    :type enforce_dtypes: bool, optional
    :param ignore_discarded: ignore entries such that discard=1, defaults to True
    :type ignore_discarded: bool, optional

    Attributes:
    :ivar path: path to the root of the dataset.
    :vartype path: str
    :ivar recordings: pandas dataframe representation of this dataset metadata/recordings.csv
    :vartype recordings: class:`pd.DataFrame`
    :ivar children: pandas dataframe representation of this dataset metadata/children.csv
    :vartype children: class:`pd.DataFrame`
    """

    CHILDREN_COLUMNS = [
        IndexColumn(
            name="experiment",
            description="one word to capture the unique ID of the data collection effort; for instance Tsimane_2018, solis-intervention-pre",
            required=True,
            vfield=str,
        ),
        IndexColumn(
            name="child_id",
            description="unique child ID -- unique within the experiment (Id could be repeated across experiments to refer to different children)",
            unique=True,
            required=True,
            dtype="string",
            vfield=str,
        ),
        IndexColumn(
            name="child_dob",
            description="child's date of birth",
            required=True,
            datetime={"%Y-%m-%d"},
            vfield=datetime.date,
        ),
        IndexColumn(
            name="location_id",
            description="Unique location ID -- only specify here if children never change locations in this culture; otherwise, specify in the recordings metadata",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="child_sex",
            description="f= female, m=male",
            choices=["m", "M", "f", "F", "NA"],
            vfield=(
                Poptional[Annotated[str, StringConstraints(pattern=r"m|M|F|f|NA")]],
                None,
            ),
        ),
        IndexColumn(
            name="language",
            description='main language the child is exposed to; small caps; eg "french"; "english"',
            vfield=(
                Poptional[Annotated[str, StringConstraints(pattern=r"^\w+$")]],
                None,
            ),
        ),
        IndexColumn(
            name="languages",
            description='list languages child is exposed to separating them with ; and indicating the percentage if one is available; eg: "french 35%; english 65%"',
            vfield=(
                Poptional[
                    Annotated[
                        str,
                        StringConstraints(
                            pattern=r"^\w+( (100|(\d\d)|\d)%)?(;\w+( (100|(\d\d)|\d)%)?)*$"
                        ),
                    ]
                ],
                None,
            ),
        ),
        IndexColumn(
            name="mat_ed",
            description="maternal years of education",
            # vfield=(Poptional[NonNegativeInt], None),
        ),
        IndexColumn(
            name="fat_ed",
            description="paternal years of education",
            # vfield=(Poptional[NonNegativeInt], None),
        ),
        IndexColumn(
            name="car_ed",
            description="years of education of main caregiver (if not mother or father)",
            vfield=(Poptional[NonNegativeInt], None),
        ),
        IndexColumn(
            name="monoling",
            description="whether the child is monolingual (Y) or not (N)",
            choices=["Y", "N", "NA"],
            vfield=(
                Poptional[Annotated[str, StringConstraints(pattern=r"Y|N|NA")]],
                None,
            ),
        ),
        IndexColumn(
            name="monoling_criterion",
            description='how monoling was decided; eg "we asked families which languages they spoke in the home"',
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="normative",
            description="whether the child is normative (Y) or not (N)",
            choices=["Y", "N", "NA"],
            vfield=(
                Poptional[Annotated[str, StringConstraints(pattern=r"Y|N|NA")]],
                None,
            ),
        ),
        IndexColumn(
            name="normative_criterion",
            description='how normative was decided; eg "unless the caregivers volunteered information whereby the child had a problem, we consider them normative by default"',
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="mother_id",
            description="unique ID of the mother",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="father_id",
            description="unique ID of the father",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="order_of_birth",
            description="child order of birth",
            regex=r"(\d+(\.\d+)?)",
            required=False,
            vfield=(Poptional[PositiveInt], None),
        ),
        IndexColumn(
            name="n_of_siblings",
            description="amount of siblings",
            regex=r"(\d+(\.\d+)?)",
            required=False,
            vfield=(Poptional[NonNegativeInt], None),
        ),
        IndexColumn(
            name="household_size",
            description="number of people living in the household (adults+children)",
            regex=r"(\d+(\.\d+)?)",
            required=False,
            vfield=(Poptional[PositiveInt], None),
        ),
        IndexColumn(
            name="dob_criterion",
            description="determines whether the date of birth is known exactly or extrapolated e.g. from the age. Dates of birth are assumed to be known exactly if this column is NA or unspecified.",
            choices=["extrapolated", "exact", "reported", "innacurate"],
            required=False,
            vfield=(
                Poptional[
                    Annotated[
                        str,
                        StringConstraints(
                            pattern=r"extrapolated|exact|reported|innacurate"
                        ),
                    ]
                ],
                None,
            ),
        ),
        IndexColumn(
            name="dob_accuracy",
            description="date of birth accuracy",
            choices=[
                "day",
                "week",
                "month",
                "year",
                "other",
                "innacurate",
                "NA",
            ],  # innacurate shows the dob isn't representative of the child's age; analysis should not use the age of the participant
            vfield=(
                Poptional[
                    Annotated[
                        str,
                        StringConstraints(
                            pattern=r"day|week|month|year|other|innacurate|NA"
                        ),
                    ]
                ],
                None,
            ),
        ),
        IndexColumn(
            name="discard",
            description="set to 1 if item should be discarded in analyses",
            choices=["0", "1"],
            required=False,
            dtype="string",
            vfield=(Poptional[Annotated[str, StringConstraints(pattern=r"0|1")]], None),
        ),
    ]

    RECORDINGS_COLUMNS = [
        IndexColumn(
            name="experiment",
            description="one word to capture the unique ID of the data collection effort; for instance Tsimane_2018, solis-intervention-pre",
            required=True,
            vfield=str,
        ),
        IndexColumn(
            name="recording_filename",
            description="the path to the file from the root of “recordings”). It MUST be unique (two recordings cannot point towards the same file).",
            required=True,
            filename=True,
            directory=RAW_RECORDINGS,
            unique=True,
            dtype="string",
            vfield=str,
        ),
        IndexColumn(
            name="child_id",
            description="unique child ID -- unique within the experiment (Id could be repeated across experiments to refer to different children)",
            required=True,
            dtype="string",
            vfield=str,
        ),
        IndexColumn(
            name="date_iso",
            description="date in which recording was started in ISO (eg 2020-09-17)",
            required=True,
            datetime={"%Y-%m-%d"},
            vfield=datetime.date,
        ),
        IndexColumn(
            name="start_time",
            description="local time in which recording was started in format 24-hour (H)H:MM:SS or (H)H:MM; if minutes or seconds are unknown, use 00. ‘NA’ if unknown, this will raise a Warning when validating as some analysis that rely on times will not consider this recordings.",
            required=True,
            datetime={"%H:%M", "%H:%M:%S"},
            vfield=Annotated[
                str,
                StringConstraints(
                    pattern=r"^(NA|([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d)?)$"
                ),
            ],
        ),
        IndexColumn(
            name="recording_type",
            description="video, audio",
            required=True,
            choices=["video", "audio"],
            vfield=Annotated[str, StringConstraints(pattern=r"audio|video")],
        ),
        IndexColumn(
            name="recording_device_type",
            description="lena, usb, olympus, babylogger (lowercase), izyrec",
            required=True,
            choices=["lena", "usb", "olympus", "babylogger", "izyrec", "unknown"],
            vfield=Annotated[
                str,
                StringConstraints(
                    pattern=r"lena|usb|olympus|babylogger|izyrec|unknown"
                ),
            ],
        ),
        IndexColumn(
            name="duration",
            description="duration of the audio, in milliseconds",
            regex=r"([0-9]+)",
            dtype="Int64",
            vfield=(Poptional[PositiveInt], None),
        ),
        IndexColumn(
            name="session_id",
            description="identifier of the recording session.",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="session_offset",
            description="offset (in milliseconds) of the recording with respect to other recordings that are part of the same session. Each recording session is identified by their `session_id`.",
            regex=r"[0-9]+",
            vfield=(Poptional[NonNegativeInt], None),
        ),
        IndexColumn(
            name="recording_device_id",
            description="unique ID of the recording device",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="experimenter",
            description="who collected the data (could be anonymized ID)",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="location_id",
            description="unique location ID -- can be specified at the level of the child (if children do not change locations)",
            dtype="string",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="its_filename",
            description="its_filename",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="upl_filename",
            description="upl_filename",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="trs_filename",
            description="trs_filename",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="lena_id",
            description="",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="lena_recording_num",
            description="value of the corresponding <Recording> num's attribute, for LENA recordings that have been split into contiguous parts",
            dtype="Int64",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="might_feature_gaps",
            description="1 if the audio cannot be guaranteed to be a continuous block with no time jumps, 0 or NA or undefined otherwise.",
            function=is_boolean,
            vfield=(
                Poptional[Annotated[str, StringConstraints(pattern=r"0|1|NA")]],
                None,
            ),
        ),
        IndexColumn(
            name="start_time_accuracy",
            description="Accuracy of start_time for this recording. If not specified, assumes second-accuray.",
            choices=["second", "minute", "hour", "reliable", "NA"],
            vfield=(
                Poptional[
                    Annotated[
                        str,
                        StringConstraints(pattern=r"second|minute|hour|reliable|NA"),
                    ]
                ],
                None,
            ),
        ),
        IndexColumn(
            name="noisy_setting",
            description="1 if the audio may be noisier than the childs usual day, 0 or undefined otherwise",
            function=is_boolean,
            vfield=(Poptional[bool], None),
        ),
        IndexColumn(
            name="notes",
            description="free-style notes about individual recordings (avoid tabs and newlines)",
            dtype="str",
            vfield=(Poptional[str], None),
        ),
        IndexColumn(
            name="discard",
            description="set to 1 if item should be discarded in analyses",
            choices=["0", "1"],
            required=False,
            dtype="string",
            vfield=(Poptional[Annotated[str, StringConstraints(pattern=r"0|1")]], None),
        ),
    ]

    CONVERTED_COLUMNS = [
        IndexColumn(
            name="original_filename",
            description="name of the recording in the main index",
            required=True,
            filename=True,
            unique=True,
            dtype="string",
        ),
        IndexColumn(
            name="converted_filename",
            description="name of the recording file in the converted space",
            required=True,
            filename=True,
            unique=True,
            dtype="string",
        ),
        IndexColumn(
            name="success",
            description="success of the conversion",
            dtype="bool",
        ),
        IndexColumn(
            name="error",
            description="error description if relevant",
            required=False,
            dtype="string",
        ),
        IndexColumn(
            name="parameters",
            description="file storing the parameters of the conversion",
            required=False,
            dtype="string",
        ),
    ]

    DOCUMENTATION_COLUMNS = [
        IndexColumn(
            name="variable",
            description="name of the variable",
            unique=True,
            required=True,
        ),
        IndexColumn(
            name="description", description="a definition of this field", required=True
        ),
        IndexColumn(name="values", description="a summary of authorized values"),
        IndexColumn(name="scope", description="which group of users has access to it"),
        IndexColumn(
            name="annotation_set",
            description="for annotations: which set(s) contain this variable",
        ),
    ]

    REC_COL_REF = {c.name: c for c in RECORDINGS_COLUMNS}


    def __init__(
        self,
        path: Union[Path, str],
        enforce_dtypes: bool = True,
        ignore_discarded: bool = True,
    ):
        """Initialize the dataset, the parameters are described in the class documentation."""
        self.loaded = False
        self.path = Path(path)
        self.experiment = None
        self.enforce_dtypes = enforce_dtypes
        self.ignore_discarded = ignore_discarded

        self.errors = []
        self.warnings = []
        self.children = None
        self.recordings = None

        self.discarded_children = None
        self.discarded_recordings = None

        self.children_metadata_origin = None
        self.recordings_metadata_origin = None
        # whether the last read() accumulated the additional (confidential) metadata
        self.accumulated = True

        self.converted_recordings_hashtable = {}

    def accumulate_metadata(
        self,
        table: str,
        df: pd.DataFrame,
        columns: list,
        merge_column: str,
        verbose=False,
    ) -> pd.DataFrame:
        """Merge the additional metadata files of a table into its dataframe.

        :param table: name of the table (children or recordings)
        :type table: str
        :param df: dataframe to complete
        :type df: pd.DataFrame
        :param columns: columns of the table
        :type columns: list
        :param merge_column: column used to merge the metadata
        :type merge_column: str
        :param verbose: whether to warn about overwritten columns, defaults to False
        :type verbose: bool, optional
        :return: dataframe completed with the additional metadata
        :rtype: pd.DataFrame
        """
        md_path = self.path / METADATA_FOLDER / table

        if not md_path.exists():
            return df

        md = pd.DataFrame(
            [{"path": f, "basename": f.name} for f in md_path.rglob("*.csv")]
        )

        if not len(md):
            return df

        md.sort_values("basename", ascending=False, inplace=True)

        duplicates = md.groupby("basename").agg(
            paths=("path", list),
            count=("path", len),
        )
        duplicates = duplicates[duplicates["count"] >= 2].reset_index()

        if len(duplicates):
            raise ValueError(
                "ambiguous filenames detected:\n{}".format(
                    "\n".join(
                        duplicates.apply(
                            lambda d: "{} found as {}".format(
                                d["basename"], d["paths"]
                            ),
                            axis=1,
                        ).tolist()
                    )
                )
            )

        for md in md["path"].tolist():
            if not md.exists():
                continue

            table = IndexTable(table, md, columns, enforce_dtypes=self.enforce_dtypes)
            dataframe = table.read()

            replaced_columns = (set(df.columns) & set(dataframe.columns)) - {
                merge_column
            }
            if verbose and len(replaced_columns):
                logger_project.warning(
                    "column(s) {} overwritten by {}".format(
                        ",".join(replaced_columns), md
                    )
                )

            df["line"] = df.index
            df = df.merge(
                dataframe, how="left", suffixes=("_old", ""), on=merge_column
            ).set_index("line")
            for col in replaced_columns:
                df[col] = df[col].where(df[col].notnull(), df[col + "_old"])
                df = df.drop(columns=[col + "_old"])

        return df

    def read(self, verbose=False, accumulate=True) -> Self:
        """Read the metadata from the project and stores it in recordings and children attributes

        :param verbose: read with additional output
        :type verbose: bool
        :param accumulate: add metadata from subfolders (usually confidential metadata)
        :type accumulate: bool
        :return: ChildProject object after reading
        :rtype: ChildProject
        """
        self.ct = IndexTable(
            "children",
            self.path / METADATA_FOLDER / CHILDREN_CSV,
            self.CHILDREN_COLUMNS,
            enforce_dtypes=self.enforce_dtypes,
            validator=ChildValidator,
        )
        self.rt = IndexTable(
            "recordings",
            self.path / METADATA_FOLDER / RECORDINGS_CSV,
            self.RECORDINGS_COLUMNS,
            enforce_dtypes=self.enforce_dtypes,
            validator=RecordingValidator,
        )

        self.children = self.ct.read()
        self.recordings = self.rt.read()
        self.discarded_recordings = pd.DataFrame(
            columns=[col.name for col in self.RECORDINGS_COLUMNS if col.required]
        )
        self.discarded_children = pd.DataFrame(
            columns=[col.name for col in self.CHILDREN_COLUMNS if col.required]
        )

        # accumulate additional metadata (optional)
        if accumulate:
            self.ct.df = self.accumulate_metadata(
                "children", self.children, self.CHILDREN_COLUMNS, "child_id", verbose
            )
            self.rt.df = self.accumulate_metadata(
                "recordings",
                self.recordings,
                self.RECORDINGS_COLUMNS,
                "recording_filename",
                verbose,
            )

        if self.ignore_discarded and "discard" in self.ct.df:
            self.ct.df["discard"] = (
                pd.to_numeric(self.ct.df["discard"], errors="coerce")
                .fillna(0)
                .astype("Int64")
                .astype("string")
            )
            self.discarded_children = self.ct.df[self.ct.df["discard"] == "1"]
            self.ct.df = self.ct.df[self.ct.df["discard"] != "1"]

        if self.ignore_discarded and "discard" in self.rt.df:
            self.rt.df["discard"] = (
                pd.to_numeric(self.rt.df["discard"], errors="coerce")
                .fillna(0)
                .astype("Int64")
                .astype("string")
            )
            self.discarded_recordings = self.rt.df[self.rt.df["discard"] == "1"]
            self.rt.df = self.rt.df[self.rt.df["discard"] != "1"]

        self.children = self.ct.df
        self.recordings = self.rt.df

        # not sure what to use if no row in children, let's just put the folder name as a replacement?
        exp = (
            self.children.iloc[0]["experiment"]
            if self.children.shape[0]
            else self.path.name
        )
        self.experiment = exp
        self.loaded = True
        self.accumulated = accumulate

        return self

    def read_profile(self, profile: str) -> pd.DataFrame:
        """
        Read profile index, return index in DataFrame form

        :param profile: profile to read index from
        :type profile: str
        :return: index of the profile
        :rtype: pd.DataFrame
        """
        index = self.path / CONVERTED_RECORDINGS / profile / RECORDINGS_CSV
        conv_table = IndexTable(
            f"{profile}_index",
            index,
            self.CONVERTED_COLUMNS,
            enforce_dtypes=True,
        )
        return conv_table.read()

    def _get_profiles(self) -> List[str]:
        """
        Return list of found profiles in the dataset, a profile is a collection of recordings inside the CONVERTED
        directory and indexed by a RECORDINGS_CSV csv file. This function searches for potential existing profiles

        :return: list of all found profiles in the dataset
        :rtype: list[str]
        """
        return [
            x.parents[len(RECORDINGS_CSV.parts) - 1]
            .relative_to(self.path / CONVERTED_RECORDINGS)
            .as_posix()
            for x in (self.path / CONVERTED_RECORDINGS).rglob(str(RECORDINGS_CSV))
        ]

    def add_project_file(
        self, src_path, dst_file, file_type: str, overwrite=False
    ) -> Self:
        """
        Add a file to the dataset. This function takes the path to a file, copies that file inside the dataset in
        the correct spot depending on the file type.
        The destination file can contain parent folders, which will be included in the copied file (e.g. src_path=
        "/home/user/tmp/myrec.wav", dst_file="loc1/RA5/rec001.wav", file_type='recording' ; will copy the file inside
        the dataset in a recordings/raw/loc1/RA5 folder, the file will be named rec001.wav.

        :param src_path: path to the file to add to the dataset on the system
        :type src_path: Path | str
        :param dst_file: filename as it will be stored in the dataset, with possible subfolder(s) (e.g. "location1/RA5/rec004.wav will copy the original file as rec004.wav inside folders location1 -> RA5)
        :type dst_file: Path | str
        :param file_type: type of the file to copy in order to know where it should be stored in the dataset, choose any of 'recording','metadata','extra' or 'raw', raw is just copied from the root of the dataset into any folder
        :type file_type: str
        :param overwrite: overwrite the existing destination if it already exists
        :type overwrite: bool, optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        file_path = Path(src_path)
        target_path = Path(dst_file)
        assert (
            not target_path.is_absolute()
        ), "parameter dst_file must be a relative path"
        if file_type == "recording":
            destination = self.path / RAW_RECORDINGS / target_path
        elif file_type == "extra":
            destination = self.path / EXTRA / target_path
        elif file_type == "metadata":
            destination = self.path / METADATA_FOLDER / target_path
        elif file_type == "raw":
            destination = self.path / target_path
        else:
            raise ValueError(f"unknown file_type {file_type}")

        assert (
            self.path.resolve() in destination.resolve().parents
        ), f"target destination {destination} is outside the dataset, aborting"
        if not overwrite and destination.exists():
            raise FileExistsError(
                f"target destination {destination} already exists, to overwrite it anyway, put the parameter overwrite as True"
            )
        assert (
            not destination.is_symlink()
        ), f"target destination {destination} is annexed data in the dataset, please unlock it if you want to change its content"

        if file_path.suffixes != target_path.suffixes:
            logger_project.warning(
                f"origin {file_path} and destination {target_path} have different file extensions, make sure this is intended"
            )

        os.makedirs(destination.parent, exist_ok=True)
        shutil.copyfile(file_path, destination)

        return self

    def remove_project_file(self, file, file_type: str) -> Self:
        """
        remove a file from the dataset. This function takes the path to a file, and removes it from the dataset at
        the file system level (not in the index), the file could be under folder, they need to be in the file name
        as a posix path (i.e. subfolder/file)
        The file_type is meant to define the type of file in the dataset, and each category corresponds to a subfolder
        path.

        :param file: filename as it is stored in the dataset, in the tree of its category (e.g. recordings names are \
        evaluated inside the recordings/raw folder of the dataset
        :type file: Path | str
        :param file_type: type of the file to copy in order to know where it should be stored in the dataset, choose \
        any of 'recording','metadata','extra' or 'raw', raw is just copied from the root of the dataset into any folder
        :type file_type: str
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        file_path = Path(file)
        assert not file_path.is_absolute(), "parameter file must be a relative path"
        if file_type == "recording":
            destination = self.path / RAW_RECORDINGS / file_path
        elif file_type == "extra":
            destination = self.path / EXTRA / file_path
        elif file_type == "metadata":
            destination = self.path / METADATA_FOLDER / file_path
        elif file_type == "raw":
            destination = self.path / file_path
        else:
            raise ValueError(f"unknown file_type {file_type}")

        assert (
            self.path.resolve() in destination.resolve().parents
        ), f"target file {destination} is outside the dataset, aborting"
        assert (
            not destination.is_symlink()
        ), f"target file {destination} is annexed data in the dataset, please unlock it if you want to remove it"

        destination.unlink()

        return self

    def rename_recording(
        self, recording_filename: str, new_recording_filename: str
    ) -> str:
        """
        Renames an existing recording to a specified new name. This change is written to the index of recordings, and
        spreads to converted recording profiles. the name given should be formatted as a posix path, '/' will be
        interpreted as a directory separator, even on systems using different separators.
        Will carry out the changes regardless of presence of the reference in the index. This is to account for partial
        changes already made, so not finding the recording in the index is not blocking

        :param recording_filename: recording to be changed
        :type recording_filename: str
        :param new_recording_filename: new name the recording will use
        :type new_recording_filename: str
        :return: name of the renamed recording
        :rtype: str
        """
        # Don't check if the argument is a valid reference, just loop through things to rename and do it
        # assert recording_filename in self.recordings['recording_filename'].values, (f"{recording_filename} is not "
        #                                                                            f"indexed in the dataset")
        assert (
            new_recording_filename not in self.recordings["recording_filename"].values
        ), (f"{new_recording_filename} " f"already exists in the " f"dataset")
        rec = self.get_recording_path(recording_filename)
        new_rec = self.get_recording_path(new_recording_filename)
        if rec.exists() and not new_rec.exists():
            rec.rename(new_rec)
        else:
            logger_project.warning(f"File {rec} could not be renamed to {new_rec}")
        self.recordings.loc[
            self.recordings["recording_filename"] == recording_filename,
            "recording_filename",
        ] = new_recording_filename
        self.write_recordings()
        for profile in self._get_profiles():
            index = self.read_profile(profile)
            if recording_filename in index["original_filename"].values:
                index.loc[
                    index["original_filename"] == recording_filename,
                    "original_filename",
                ] = new_recording_filename
                self.write_profile(profile, index)
        return new_recording_filename

    # ================================================================ index edition
    # The functions below add or remove children and recordings from the indexes of the dataset.
    # They only edit the public metadata (metadata/children.csv and metadata/recordings.csv), never the
    # additional (confidential) metadata files of metadata/children and metadata/recordings.
    # Every check is done before anything is changed. Index files are restored if writing fails, files are
    # deleted only once every index is written and a failed deletion is reported without stopping.

    def _table_spec(self, table: str) -> Tuple[Path, List[IndexColumn], Pandantic, str]:
        """Return the csv file, the columns, the validator and the key column of a table.

        :param table: 'children' or 'recordings'
        :type table: str
        :return: path, columns, validator and key column of the table
        :rtype: Tuple[Path, List[IndexColumn], Pandantic, str]
        """
        if table == "children":
            return (
                self.path / METADATA_FOLDER / CHILDREN_CSV,
                self.CHILDREN_COLUMNS,
                ChildValidator,
                "child_id",
            )
        if table == "recordings":
            return (
                self.path / METADATA_FOLDER / RECORDINGS_CSV,
                self.RECORDINGS_COLUMNS,
                RecordingValidator,
                "recording_filename",
            )
        raise ValueError(f"unknown table {table}")

    def _read_public_table(self, table: str) -> pd.DataFrame:
        """Read the public csv of a table, without additional metadata and with the discarded lines.

        :param table: 'children' or 'recordings'
        :type table: str
        :return: content of the csv file, indexed by line number
        :rtype: pd.DataFrame
        """
        path, columns, _, _ = self._table_spec(table)
        return IndexTable(
            table, path, columns, enforce_dtypes=self.enforce_dtypes
        ).read()

    def _normalize_table(self, table: str, df: pd.DataFrame) -> pd.DataFrame:
        """Round trip a dataframe through csv so that its values and types are the ones read from the written file.

        :param table: 'children' or 'recordings'
        :type table: str
        :param df: content of the table
        :type df: pd.DataFrame
        :return: normalized content, with the same index
        :rtype: pd.DataFrame
        """
        _, columns, _, _ = self._table_spec(table)
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        buffer.seek(0)
        normalized = IndexTable(
            table, buffer, columns, enforce_dtypes=self.enforce_dtypes
        ).read()
        normalized.index = df.index
        return normalized

    def _active_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep the lines that are not discarded, as read() does (any value other than 1 is not discarded).

        :param df: children or recordings table
        :type df: pd.DataFrame
        :return: lines that are not discarded, their discard value set to '0'
        :rtype: pd.DataFrame
        """
        if not self.ignore_discarded or "discard" not in df.columns:
            return df
        flags = pd.to_numeric(df["discard"], errors="coerce").fillna(0)
        return df[(flags != 1).values].assign(discard="0")

    def _check_tables(
        self, children: pd.DataFrame, recordings: pd.DataFrame
    ) -> List[str]:
        """Check that public children and recordings tables form a valid dataset.

        :param children: children table, discarded lines included
        :type children: pd.DataFrame
        :param recordings: recordings table, discarded lines included
        :type recordings: pd.DataFrame
        :return: errors found
        :rtype: List[str]
        """
        errors = []
        for table, df in (("children", children), ("recordings", recordings)):
            path, columns, validator, key = self._table_spec(table)
            active = self._active_rows(df)
            tmp_table = IndexTable(table, path, columns, validator=validator)
            tmp_table.df = active
            table_errors, _ = tmp_table.validate()
            errors += table_errors

            # unique values must also be unique with the discarded lines, that are kept in the csv file
            duplicated = set(df.loc[df.duplicated(subset=[key], keep=False), key])
            duplicated_active = set(
                active.loc[active.duplicated(subset=[key], keep=False), key]
            )
            if duplicated - duplicated_active:
                errors.append(
                    f"{path}: values {sorted(duplicated - duplicated_active)} of column {key} appear multiple "
                    f"times (discarded lines included), they must be unique"
                )

        active_children = self._active_rows(children)
        active_recordings = self._active_rows(recordings)

        experiments = set()
        for df in (active_children, active_recordings):
            if "experiment" in df.columns:
                experiments |= set(df["experiment"].dropna())
        if len(experiments) > 1:
            errors.append(
                f"Column <experiment> must be unique across the dataset, in both children.csv and recordings.csv ,"
                f"{len(experiments)} different values were found: {experiments}"
            )

        if "child_id" in active_recordings.columns and "child_id" in active_children:
            missing = active_recordings[
                ~active_recordings["child_id"].isin(active_children["child_id"])
            ]
            if missing.shape[0]:
                errors.append(
                    "child_ids {} in recordings table on lines {} cannot be found in the children table.".format(
                        list(missing["child_id"].unique()), list(missing.index)
                    )
                )

            if (
                "date_iso" in active_recordings.columns
                and "child_dob" in active_children.columns
                and active_recordings.shape[0]
            ):
                ages = self.compute_ages(
                    recordings=active_recordings,
                    children=active_children.drop_duplicates(
                        ["child_id"], keep="first"
                    ),
                )
                errors += [
                    f"Age at recording is negative in recordings on line {index} ({age:.1f} months). Check "
                    f"date_iso for that recording and child_dob for the corresponding child."
                    for index, age in ages[ages < 0].items()
                ]

        return errors

    @staticmethod
    def _check_edit_mode(mode: str):
        """Check the mode of a removal.

        :param mode: 'remove' or 'discard'
        :type mode: str
        """
        if mode not in INDEX_EDIT_MODES:
            raise ValueError(f"mode must be one of {INDEX_EDIT_MODES}, got '{mode}'")

    @staticmethod
    def _dataset_experiment(
        children: pd.DataFrame, recordings: pd.DataFrame
    ) -> Optional[str]:
        """Return the experiment of the dataset if there is exactly one in the tables.

        :param children: children table
        :type children: pd.DataFrame
        :param recordings: recordings table
        :type recordings: pd.DataFrame
        :return: experiment, None if there is none or several
        :rtype: Optional[str]
        """
        experiments = set()
        for df in (children, recordings):
            if "experiment" in df.columns:
                experiments |= set(df["experiment"].dropna())
        return experiments.pop() if len(experiments) == 1 else None

    def _prepare_new_rows(
        self,
        table: str,
        rows: pd.DataFrame,
        children: pd.DataFrame,
        recordings: pd.DataFrame,
    ) -> pd.DataFrame:
        """Check rows to add to a table, the experiment is filled with the one of the dataset when it is missing.

        :param table: 'children' or 'recordings'
        :type table: str
        :param rows: rows to add
        :type rows: pd.DataFrame
        :param children: current children table
        :type children: pd.DataFrame
        :param recordings: current recordings table
        :type recordings: pd.DataFrame
        :return: rows ready to be merged in the table
        :rtype: pd.DataFrame
        """
        _, columns, _, key = self._table_spec(table)
        assert_dataframe(table, rows, not_empty=True)
        rows = rows.copy()

        experiment = self._dataset_experiment(children, recordings)
        if experiment is not None:
            if "experiment" not in rows.columns:
                rows["experiment"] = experiment
            else:
                rows["experiment"] = rows["experiment"].where(
                    rows["experiment"].notna(), experiment
                )

        assert_columns_presence(table, rows, {c.name for c in columns if c.required})

        if rows[key].isna().any():
            raise ValueError(f"some {table} to add have no {key}")
        rows[key] = rows[key].astype(str)
        duplicates = rows.loc[rows[key].duplicated(), key]
        if len(duplicates):
            raise ValueError(
                f"{key} {sorted(set(duplicates))} appear several times in the {table} to add"
            )
        return rows

    def _merge_rows(
        self, table: str, public: pd.DataFrame, rows: pd.DataFrame, overwrite: bool
    ) -> pd.DataFrame:
        """Merge new rows into a table. Overwritten rows keep the line of the row they replace.

        :param table: 'children' or 'recordings'
        :type table: str
        :param public: current table, discarded lines included
        :type public: pd.DataFrame
        :param rows: rows to add
        :type rows: pd.DataFrame
        :param overwrite: replace the rows that have the same key
        :type overwrite: bool
        :return: normalized merged table
        :rtype: pd.DataFrame
        """
        _, _, _, key = self._table_spec(table)
        existing = public[key].astype(str)
        already = rows.loc[rows[key].isin(existing), key]
        if len(already) and not overwrite:
            raise ValueError(
                f"{key} {sorted(already)} already exist in the {table} index (discarded lines included), "
                f"use overwrite=True to replace them"
            )

        line_of = dict(zip(existing, public.index))
        next_line = int(public.index.max()) + 1 if len(public) else 2
        lines = []
        for value in rows[key]:
            if value in line_of:
                lines.append(line_of[value])
            else:
                lines.append(next_line)
                next_line += 1
        rows = rows.set_axis(lines, axis=0)

        combined = pd.concat([public[~existing.isin(rows[key])], rows])
        return self._normalize_table(table, combined)

    @staticmethod
    def _set_discarded(df: pd.DataFrame, mask) -> pd.DataFrame:
        """Set discard to 1 on some lines of a table.

        :param df: children or recordings table
        :type df: pd.DataFrame
        :param mask: lines to discard
        :return: updated table
        :rtype: pd.DataFrame
        """
        df = df.copy()
        if "discard" not in df.columns:
            df["discard"] = pd.Series(pd.NA, index=df.index, dtype="string")
        else:
            df["discard"] = df["discard"].astype("string")
        df.loc[mask, "discard"] = "1"
        return df

    def _confidential_values(
        self, table: str, ids: Iterable[str], columns: Iterable[str] = None
    ) -> Dict[Path, List[str]]:
        """Find the additional (confidential) metadata files that have lines for some ids.

        :param table: 'children' or 'recordings'
        :type table: str
        :param ids: values of the key column (child_id or recording_filename)
        :type ids: Iterable[str]
        :param columns: only report these columns, when they have values for the ids; defaults to None (any line)
        :type columns: Iterable[str], optional
        :return: for each file with lines for the ids, the columns concerned
        :rtype: Dict[Path, List[str]]
        """
        _, _, _, key = self._table_spec(table)
        md_path = self.path / METADATA_FOLDER / table
        found = {}
        if not md_path.exists():
            return found
        ids = set(_to_list(ids))
        columns = None if columns is None else set(columns) - {key}
        for f in sorted(md_path.rglob("*.csv")):
            if not f.exists():
                continue
            try:
                df = pd.read_csv(f, dtype=str)
            except Exception as e:
                logger_project.warning("could not read %s: %s", f, e)
                continue
            if key not in df.columns:
                continue
            lines = df[df[key].isin(ids)]
            if not lines.shape[0]:
                continue
            if columns is None:
                found[f] = [c for c in df.columns if c != key]
            else:
                overlap = [
                    c for c in df.columns if c in columns and lines[c].notna().any()
                ]
                if overlap:
                    found[f] = overlap
        return found

    def _warn_confidential_overrides(self, table: str, rows: pd.DataFrame):
        """Warn when edited public values are overridden by additional (confidential) metadata.

        :param table: 'children' or 'recordings'
        :type table: str
        :param rows: rows that were written
        :type rows: pd.DataFrame
        """
        _, _, _, key = self._table_spec(table)
        for f, cols in self._confidential_values(
            table, rows[key], columns=rows.columns
        ).items():
            logger_project.warning(
                "columns %s of the %s that were written also have values in %s, those values override the public "
                "ones when the dataset is read with additional metadata (accumulate=True)",
                cols,
                table,
                f,
            )

    def _warn_confidential_leftovers(self, table: str, ids: Iterable[str]):
        """Warn when removed ids still have lines in additional (confidential) metadata files, which are not edited.

        :param table: 'children' or 'recordings'
        :type table: str
        :param ids: removed values of the key column
        :type ids: Iterable[str]
        """
        _, _, _, key = self._table_spec(table)
        for f in self._confidential_values(table, ids):
            logger_project.warning(
                "%s still has lines for the removed %s, it is not edited by this function, remove them yourself",
                f,
                table,
            )

    def _annotations_of(self, recording_filenames: Iterable[str]) -> pd.DataFrame:
        """Read the annotations index (without the AnnotationManager) to find annotations of some recordings.

        :param recording_filenames: recordings
        :type recording_filenames: Iterable[str]
        :return: lines of the annotations index (set and recording_filename) referencing the recordings
        :rtype: pd.DataFrame
        """
        empty = pd.DataFrame(columns=["set", "recording_filename"])
        path = self.path / ANNOTATIONS_INDEX
        if not path.exists():
            return empty
        try:
            index = pd.read_csv(
                path,
                dtype=str,
                usecols=lambda c: c in ("set", "recording_filename"),
            )
        except pd.errors.EmptyDataError:
            return empty
        if "recording_filename" not in index.columns:
            return empty
        return index[index["recording_filename"].isin(set(recording_filenames))]

    def _check_annotation_manager(self, am):
        """Check that an AnnotationManager given to a removal manages the annotations of this dataset.

        :param am: AnnotationManager, or None
        :type am: AnnotationManager, optional
        """
        if am is None:
            return
        # local import, annotations.py imports this module
        from .annotations import AnnotationManager

        if not isinstance(am, AnnotationManager):
            raise ValueError(f"am must be an AnnotationManager, got {type(am)}")
        if Path(am.project.path).resolve() != self.path.resolve():
            raise ValueError(
                f"am manages the annotations of {am.project.path}, not of this dataset ({self.path})"
            )

    def _refresh(self):
        """Read the dataset again after its indexes were changed, if it was loaded."""
        self.converted_recordings_hashtable = {}
        if self.loaded:
            self.read(accumulate=self.accumulated)

    def _commit_index_changes(
        self,
        children: pd.DataFrame = None,
        recordings: pd.DataFrame = None,
        profiles: Dict[str, pd.DataFrame] = None,
        annotations: tuple = None,
        files_to_delete: Iterable[Path] = (),
        validate: bool = True,
    ) -> List[Path]:
        """Write new versions of indexes, restoring all of them if anything fails, then delete files.

        :param children: new children table, None to keep it unchanged
        :type children: pd.DataFrame, optional
        :param recordings: new recordings table, None to keep it unchanged
        :type recordings: pd.DataFrame, optional
        :param profiles: new indexes of conversion profiles, by profile name
        :type profiles: Dict[str, pd.DataFrame], optional
        :param annotations: (AnnotationManager, new annotations index), None to keep it unchanged
        :type annotations: tuple, optional
        :param files_to_delete: files deleted once every index is written
        :type files_to_delete: Iterable[Path]
        :param validate: check that children and recordings tables form a valid dataset first
        :type validate: bool
        :return: files that could not be deleted
        :rtype: List[Path]
        """
        profiles = profiles or {}
        files_to_delete = list(files_to_delete)

        index_paths = []
        if annotations is not None:
            index_paths.append(self.path / ANNOTATIONS_INDEX)
        for profile in profiles:
            index_paths.append(
                self.path / CONVERTED_RECORDINGS / profile / RECORDINGS_CSV
            )
        if recordings is not None:
            index_paths.append(self.path / METADATA_FOLDER / RECORDINGS_CSV)
        if children is not None:
            index_paths.append(self.path / METADATA_FOLDER / CHILDREN_CSV)

        _check_index_paths(index_paths)
        _check_not_annexed(files_to_delete, "deleted")

        if validate:
            errors = self._check_tables(
                (
                    children
                    if children is not None
                    else self._read_public_table("children")
                ),
                (
                    recordings
                    if recordings is not None
                    else self._read_public_table("recordings")
                ),
            )
            if errors:
                raise ValueError(
                    "the changes would make the dataset invalid, nothing was changed:\n"
                    + "\n".join(errors)
                )

        previous_annotations = (
            annotations[0].annotations if annotations is not None else None
        )
        try:
            with _rollback_indexes(index_paths):
                if annotations is not None:
                    am, kept = annotations
                    am.annotations = kept
                    am.write()
                for profile, index in profiles.items():
                    _write_index(
                        index,
                        self.path / CONVERTED_RECORDINGS / profile / RECORDINGS_CSV,
                    )
                if recordings is not None:
                    _write_index(
                        recordings, self.path / METADATA_FOLDER / RECORDINGS_CSV
                    )
                if children is not None:
                    _write_index(children, self.path / METADATA_FOLDER / CHILDREN_CSV)
        except BaseException:
            if annotations is not None:
                annotations[0].annotations = previous_annotations
            raise

        failed = _delete_files(files_to_delete)
        if annotations is not None:
            annotations[0]._read_sets_metadata()
        self._refresh()
        return failed

    def _plan_recordings_removal(
        self,
        recording_filenames: Iterable[str],
        recordings: pd.DataFrame,
        remove_annotations: bool,
        remove_converted: bool,
        am=None,
    ) -> dict:
        """Prepare the removal of recordings and of what references them, without changing anything.

        :param recording_filenames: recordings to remove
        :type recording_filenames: Iterable[str]
        :param recordings: current recordings table, discarded lines included
        :type recordings: pd.DataFrame
        :param remove_annotations: unimport the annotations of the recordings, otherwise fail if there are any
        :type remove_annotations: bool
        :param remove_converted: remove the converted recordings, otherwise fail if there are any
        :type remove_converted: bool
        :param am: AnnotationManager used to unimport the annotations, a new one is created if None
        :type am: AnnotationManager, optional
        :return: arguments for _commit_index_changes
        :rtype: dict
        """
        names = set(recording_filenames)
        plan = {
            "recordings": recordings[~recordings["recording_filename"].isin(names)],
            "profiles": {},
            "annotations": None,
            "files_to_delete": [],
        }
        errors = []

        linked = self._annotations_of(names)
        if linked.shape[0]:
            if not remove_annotations:
                errors.append(
                    f"{linked.shape[0]} annotation(s) of sets {sorted(set(linked['set']))} reference these "
                    f"recordings, use remove_annotations=True to unimport them along with the recordings"
                )
            else:
                if am is None:
                    # local import, annotations.py imports this module
                    from .annotations import AnnotationManager

                    am = AnnotationManager(self)
                else:
                    # plan from the index on disk, not from a possibly outdated in-memory copy
                    am.read()
                kept, _, files = am._plan_annotations_removal(
                    recording_filenames=names
                )
                plan["annotations"] = (am, kept)
                plan["files_to_delete"] += files

        for profile in self._get_profiles():
            index = self.read_profile(profile)
            converted = index[index["original_filename"].isin(names)]
            if not converted.shape[0]:
                continue
            if not remove_converted:
                errors.append(
                    f"profile {profile} has converted versions of recordings "
                    f"{sorted(set(converted['original_filename']))}, use remove_converted=True to remove them "
                    f"along with the recordings"
                )
                continue
            plan["profiles"][profile] = index[~index["original_filename"].isin(names)]
            plan["files_to_delete"] += [
                self.path / CONVERTED_RECORDINGS / profile / f
                for f in converted["converted_filename"].dropna()
            ]

        if errors:
            raise ValueError(
                "cannot remove the recordings, nothing was changed:\n"
                + "\n".join(errors)
            )

        plan["files_to_delete"] += [
            self.path / RAW_RECORDINGS / name for name in sorted(names)
        ]
        return plan

    def add_children(self, children: pd.DataFrame, overwrite: bool = False) -> Self:
        """Add children to the index of the dataset (metadata/children.csv).
        The new children are validated, and the dataset with them must validate, before anything is written.
        If the column experiment is missing or empty, it is filled with the experiment of the dataset.
        Only the public metadata is edited, a warning is given if the confidential metadata overrides the values
        written.

        :param children: children to add, one per row
        :type children: pd.DataFrame
        :param overwrite: replace the children that already exist (discarded ones included) with the same child_id. The whole line is replaced, columns not given become empty. defaults to False
        :type overwrite: bool, optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        public_children = self._read_public_table("children")
        public_recordings = self._read_public_table("recordings")
        rows = self._prepare_new_rows(
            "children", children, public_children, public_recordings
        )
        updated = self._merge_rows("children", public_children, rows, overwrite)
        self._commit_index_changes(children=updated)
        self._warn_confidential_overrides("children", rows)
        return self

    def remove_children(
        self,
        child_ids,
        mode: str = "remove",
        cascade: bool = False,
        remove_annotations: bool = False,
        remove_converted: bool = False,
        am=None,
    ) -> Self:
        """Remove or discard children from the index of the dataset (metadata/children.csv).

        With mode='discard', the children and all their recordings get discard=1, annotations and files are kept.
        With mode='remove', the children lines are deleted (discarded children can be removed as well). If
        recordings (discarded ones included) still belong to the children, this fails unless cascade=True, in which
        case the recordings are removed as with remove_recordings.

        :param child_ids: child_id(s) to remove
        :type child_ids: str | List[str]
        :param mode: 'remove' to delete the lines, 'discard' to set discard=1, defaults to 'remove'
        :type mode: str, optional
        :param cascade: remove the recordings of the children as well (mode='remove'), defaults to False
        :type cascade: bool, optional
        :param remove_annotations: when cascading, unimport the annotations of the removed recordings, defaults to False
        :type remove_annotations: bool, optional
        :param remove_converted: when cascading, remove the converted versions of the removed recordings, defaults to False
        :type remove_converted: bool, optional
        :param am: when cascading with remove_annotations, AnnotationManager of this dataset to unimport the annotations with, so that it stays up to date (it is read again from disk first). A new one is created if None, any other AnnotationManager already open is then outdated. defaults to None
        :type am: AnnotationManager, optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        self._check_edit_mode(mode)
        self._check_annotation_manager(am)
        ids = _to_list(child_ids)
        children = self._read_public_table("children")
        recordings = self._read_public_table("recordings")

        unknown = sorted(set(ids) - set(children["child_id"].astype(str)))
        if unknown:
            raise ValueError(
                f"child_id {unknown} not found in {METADATA_FOLDER / CHILDREN_CSV}"
            )
        selected = children["child_id"].astype(str).isin(ids)
        linked = recordings[recordings["child_id"].astype(str).isin(ids)]

        if mode == "discard":
            if remove_annotations or remove_converted:
                logger_project.warning(
                    "remove_annotations and remove_converted are ignored when discarding, "
                    "annotations and converted recordings are kept"
                )
            updated_recordings = None
            if linked.shape[0]:
                logger_project.info(
                    "discarding the recordings %s of the discarded children",
                    sorted(linked["recording_filename"]),
                )
                updated_recordings = self._normalize_table(
                    "recordings",
                    self._set_discarded(recordings, recordings.index.isin(linked.index)),
                )
            self._commit_index_changes(
                children=self._normalize_table(
                    "children", self._set_discarded(children, selected)
                ),
                recordings=updated_recordings,
            )
            return self

        plan = {}
        if linked.shape[0]:
            if not cascade:
                raise ValueError(
                    f"recordings {sorted(linked['recording_filename'])} still belong to children {ids}, "
                    f"use cascade=True to remove them as well, nothing was changed"
                )
            plan = self._plan_recordings_removal(
                linked["recording_filename"].astype(str).tolist(),
                recordings,
                remove_annotations,
                remove_converted,
                am=am,
            )

        self._commit_index_changes(children=children[~selected], **plan)
        self._warn_confidential_leftovers("children", ids)
        if linked.shape[0]:
            self._warn_confidential_leftovers(
                "recordings", linked["recording_filename"].astype(str)
            )
        return self

    def add_recordings(
        self,
        recordings: pd.DataFrame,
        depth: int = 0,
        overwrite: bool = False,
        convert_standard: bool = True,
        threads: int = 1,
    ) -> Self:
        """Add recordings to the dataset: copy their files in the raw recordings and index them
        (metadata/recordings.csv).

        The dataframe has one recording per row, with a column 'src_path' (path to the file to add on the system,
        not written in the index) and the metadata of the recording. Its recording_filename (path inside the raw
        recordings, possibly with subfolders) is used if given, otherwise it is built from the name of the source file,
        keeping `depth` levels of its parent folders. A source file already at its destination is indexed without
        being copied. If the column experiment is missing or empty, it is filled with the experiment of the dataset.

        Everything is checked before anything changes. If writing the index fails, the copied files are deleted and
        the overwritten ones restored. The standard conversion is then run on the new recordings that are not
        discarded; if it fails, a warning is given and the recordings stay added.

        :param recordings: recordings to add, with a 'src_path' column
        :type recordings: pd.DataFrame
        :param depth: number of parent folders of the source file kept in recording_filename when it is not given, 0 puts the recording at the root of the raw recordings, defaults to 0
        :type depth: int, optional
        :param overwrite: replace recordings (discarded ones included) and files that already exist, defaults to False
        :type overwrite: bool, optional
        :param convert_standard: convert the new recordings to the standard profile, defaults to True
        :type convert_standard: bool, optional
        :param threads: number of threads used by the standard conversion, defaults to 1
        :type threads: int, optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        assert_dataframe("recordings", recordings, not_empty=True)
        assert_columns_presence("recordings", recordings, {SRC_PATH_COLUMN})
        rows = recordings.copy()

        if rows[SRC_PATH_COLUMN].isna().any():
            raise ValueError(f"some recordings to add have no {SRC_PATH_COLUMN}")
        sources = [Path(p) for p in rows[SRC_PATH_COLUMN]]
        missing = [str(s) for s in sources if not s.is_file()]
        if missing:
            raise FileNotFoundError(f"source files {missing} do not exist")

        if "recording_filename" not in rows.columns:
            rows["recording_filename"] = pd.NA
        rows["recording_filename"] = [
            _filename_from_source(src, depth) if pd.isna(name) else Path(name).as_posix()
            for src, name in zip(sources, rows["recording_filename"])
        ]
        rows = rows.drop(columns=[SRC_PATH_COLUMN])

        public_children = self._read_public_table("children")
        public_recordings = self._read_public_table("recordings")
        rows = self._prepare_new_rows(
            "recordings", rows, public_children, public_recordings
        )

        raw = self.path / RAW_RECORDINGS
        names = rows["recording_filename"].tolist()
        destinations = [raw / name for name in names]
        outside = [
            name
            for name, dst in zip(names, destinations)
            if Path(name).is_absolute()
            or raw.resolve() not in _resolve_location(dst).parents
        ]
        if outside:
            raise ValueError(
                f"recording_filename {outside} would be outside of {RAW_RECORDINGS}"
            )
        in_place = [
            src.resolve() == dst.resolve() for src, dst in zip(sources, destinations)
        ]
        _check_not_annexed(
            [d for d, p in zip(destinations, in_place) if not p], "overwritten"
        )

        indexed = set(public_recordings["recording_filename"].astype(str))
        if not overwrite:
            existing = [
                str(dst)
                for name, dst, p in zip(names, destinations, in_place)
                if not p and dst.exists() and name not in indexed
            ]
            if existing:
                raise FileExistsError(
                    f"files {existing} already exist in the dataset, use overwrite=True to replace them"
                )

        updated = self._merge_rows("recordings", public_recordings, rows, overwrite)
        errors = self._check_tables(public_children, updated)
        if errors:
            raise ValueError(
                "the recordings would make the dataset invalid, nothing was changed:\n"
                + "\n".join(errors)
            )
        index_path = self.path / METADATA_FOLDER / RECORDINGS_CSV
        _check_index_paths([index_path])

        backups = {}
        copied = []
        try:
            with _rollback_indexes([index_path]):
                for src, name, dst, p in zip(sources, names, destinations, in_place):
                    if p:
                        continue
                    if dst.exists():
                        backup = dst.with_name(f".{dst.name}.childproject-backup")
                        os.replace(dst, backup)
                        backups[dst] = backup
                    copied.append(dst)
                    self.add_project_file(src, name, "recording")
                _write_index(updated, index_path)
        except BaseException:
            for dst in copied:
                try:
                    if dst.exists():
                        dst.unlink()
                except OSError as e:
                    logger_project.error("could not delete the copied file %s: %s", dst, e)
            for dst, backup in backups.items():
                try:
                    os.replace(backup, dst)
                except OSError as e:
                    logger_project.error(
                        "could not restore %s from %s: %s", dst, backup, e
                    )
            raise

        _delete_files(backups.values())
        self._refresh()
        self._warn_confidential_overrides("recordings", rows)

        if convert_standard:
            to_convert = self._active_rows(rows)["recording_filename"].tolist()
            if to_convert:
                self._convert_to_standard(to_convert, threads)
        return self

    def _convert_to_standard(self, recording_filenames: List[str], threads: int = 1):
        """Run the standard conversion on some recordings, warning on failure without stopping.

        :param recording_filenames: recordings to convert
        :type recording_filenames: List[str]
        :param threads: number of threads, defaults to 1
        :type threads: int, optional
        """
        try:
            # local import, the pipelines import this module
            from .pipelines.processors import AudioProcessingPipeline

            AudioProcessingPipeline().run(
                str(self.path),
                "standard",  # processor AudioStandard, which writes the STANDARD_PROFILE
                threads=threads,
                recordings=recording_filenames,
            )
        except Exception as e:
            logger_project.warning(
                "the standard conversion of the added recordings failed (%s), the recordings were added anyway, "
                "convert them with the 'standard' audio processor",
                e,
            )
            return
        finally:
            self.converted_recordings_hashtable = {}

        try:
            index = self.read_profile(STANDARD_PROFILE.as_posix())
        except FileNotFoundError:
            index = pd.DataFrame(columns=["original_filename", "success"])
        converted = set(
            index.loc[index["success"] == True, "original_filename"].astype(str)
        )
        failed = sorted(set(recording_filenames) - converted)
        if failed:
            logger_project.warning(
                "the standard conversion failed for recordings %s, they were added anyway, "
                "convert them with the 'standard' audio processor",
                failed,
            )

    def remove_recordings(
        self,
        recording_filenames,
        mode: str = "remove",
        remove_annotations: bool = False,
        remove_converted: bool = False,
        am=None,
    ) -> Self:
        """Remove or discard recordings from the dataset.

        With mode='discard', the recordings get discard=1, annotations and files are kept.
        With mode='remove', the lines are deleted from metadata/recordings.csv (discarded recordings can be removed
        as well) and the raw files deleted. This fails if annotations or converted recordings still reference the
        recordings, unless remove_annotations / remove_converted are True, in which case they are removed as well.
        Annexed (locked) files stop the process before anything changes, they must be unlocked first.

        :param recording_filenames: recording_filename(s) to remove
        :type recording_filenames: str | List[str]
        :param mode: 'remove' to delete the recordings, 'discard' to set discard=1, defaults to 'remove'
        :type mode: str, optional
        :param remove_annotations: unimport the annotations of the recordings (index lines and converted files, raw annotation files are kept), defaults to False
        :type remove_annotations: bool, optional
        :param remove_converted: remove the converted versions of the recordings in every profile, defaults to False
        :type remove_converted: bool, optional
        :param am: with remove_annotations, AnnotationManager of this dataset to unimport the annotations with, so that it stays up to date (it is read again from disk first). A new one is created if None, any other AnnotationManager already open is then outdated. defaults to None
        :type am: AnnotationManager, optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        self._check_edit_mode(mode)
        self._check_annotation_manager(am)
        names = _to_list(recording_filenames)
        recordings = self._read_public_table("recordings")

        unknown = sorted(set(names) - set(recordings["recording_filename"].astype(str)))
        if unknown:
            raise ValueError(
                f"recording_filename {unknown} not found in {METADATA_FOLDER / RECORDINGS_CSV}"
            )

        if mode == "discard":
            if remove_annotations or remove_converted:
                logger_project.warning(
                    "remove_annotations and remove_converted are ignored when discarding, "
                    "annotations and converted recordings are kept"
                )
            self._commit_index_changes(
                recordings=self._normalize_table(
                    "recordings",
                    self._set_discarded(
                        recordings,
                        recordings["recording_filename"].astype(str).isin(names),
                    ),
                )
            )
            return self

        plan = self._plan_recordings_removal(
            names, recordings, remove_annotations, remove_converted, am=am
        )
        self._commit_index_changes(**plan)
        self._warn_confidential_leftovers("recordings", names)
        return self

    def remove_converted_recordings(self, recording_filenames, profiles=None) -> Self:
        """Remove the converted versions of recordings: lines of the profile indexes and converted files.
        Raw recordings and their index are not changed.

        :param recording_filenames: original recording_filename(s) whose converted versions are removed
        :type recording_filenames: str | List[str]
        :param profiles: profile(s) to remove them from, defaults to None (every profile)
        :type profiles: str | List[str], optional
        :return: ChildProject changed object
        :rtype: ChildProject
        """
        names = set(_to_list(recording_filenames))
        available = self._get_profiles()
        profiles = available if profiles is None else _to_list(profiles)
        unknown = sorted(set(profiles) - set(available))
        if unknown:
            raise ValueError(f"profiles {unknown} not found in the dataset")

        indexes, files, found = {}, [], set()
        for profile in profiles:
            index = self.read_profile(profile)
            converted = index[index["original_filename"].isin(names)]
            if not converted.shape[0]:
                continue
            found |= set(converted["original_filename"].astype(str))
            indexes[profile] = index[~index["original_filename"].isin(names)]
            files += [
                self.path / CONVERTED_RECORDINGS / profile / f
                for f in converted["converted_filename"].dropna()
            ]

        if names - found:
            logger_project.warning(
                "recordings %s have no converted version in profiles %s",
                sorted(names - found),
                profiles,
            )
        if indexes:
            self._commit_index_changes(
                profiles=indexes, files_to_delete=files, validate=False
            )
        return self

    def dict_summary(self) -> dict:
        """Summarize the dataset (recordings, children, ages, languages) in a dictionary.

        :return: summary of the dataset
        :rtype: dict
        """
        if not self.loaded:
            self.read()
        ages = self.compute_ages()
        languages = (
            set(
                self.children["languages"]
                .dropna()
                .apply(lambda x: [name.split(" ")[0] for name in x.split(";")])
                .explode()
            )
            if "languages" in self.children.columns
            else (
                set(self.children["language"].apply(lambda x: x.split(" ")[0]))
                if "language" in self.children.columns
                else set()
            )
        )

        record = {
            "recordings": {
                "count": self.recordings.shape[0],
                "duration": (
                    int(self.recordings["duration"].sum())
                    if "duration" in self.recordings.columns
                    else None
                ),
                "first_date": self.recordings[self.recordings["date_iso"] != "NA"][
                    "date_iso"
                ].min(),
                "last_date": self.recordings[self.recordings["date_iso"] != "NA"][
                    "date_iso"
                ].max(),
                "discarded": self.discarded_recordings.shape[0],
                "devices": {
                    device: {
                        "count": self.recordings[
                            self.recordings["recording_device_type"] == device
                        ].shape[0],
                        "duration": (
                            int(
                                self.recordings[
                                    self.recordings["recording_device_type"] == device
                                ]["duration"].sum()
                            )
                            if "duration" in self.recordings.columns
                            else None
                        ),
                    }
                    for device in self.recordings["recording_device_type"].unique()
                },
            },
            "children": {
                "count": self.children.shape[0],
                "min_age": ages.min(),
                "max_age": ages.max(),
                "M": (
                    self.children[self.children["child_sex"].str.upper() == "M"].shape[
                        0
                    ]
                    if "child_sex" in self.children.columns
                    else None
                ),
                "F": (
                    self.children[self.children["child_sex"].str.upper() == "F"].shape[
                        0
                    ]
                    if "child_sex" in self.children.columns
                    else None
                ),
                "languages": {
                    language: self.children[
                        (
                            self.children["languages"].str.contains(language)
                            if "languages" in self.children.columns
                            else False
                        )
                        | (
                            self.children["language"].str.contains(language)
                            if "language" in self.children.columns
                            else False
                        )
                    ].shape[0]
                    for language in languages
                },
                "monolingual": (
                    self.children[self.children["monoling"] == "Y"].shape[0]
                    if "monoling" in self.children.columns
                    else None
                ),
                "multilingual": (
                    self.children[self.children["monoling"] == "N"].shape[0]
                    if "monoling" in self.children.columns
                    else None
                ),
                "normative": (
                    self.children[self.children["normative"] == "Y"].shape[0]
                    if "normative" in self.children.columns
                    else None
                ),
                "non-normative": (
                    self.children[self.children["normative"] == "N"].shape[0]
                    if "normative" in self.children.columns
                    else None
                ),
            },
        }
        return record

    def write_recordings(
        self,
        keep_discarded: bool = True,
        skip_validation=False,
        keep_original_columns: bool = True,
    ) -> pd.DataFrame:
        """
        Write self.recordings to the recordings csv file of the dataset.
        !! if `read()` was done with `accumulate` , you may write confidential information in recordings.csv !!

        :param keep_discarded: if True, the lines in the csv that are discarded by the dataset are kept when writing. defaults to True (when False, discarded lines disappear from the dataset)
        :type keep_discarded: bool, optional
        :param skip_validation: if True, writes the recordings without checking if the dataset is valid
        :type skip_validation: bool, optional
        :param keep_original_columns: NOT IMPLEMENTED, if True, deleting columns in the recordings dataframe will not result in them disappearing from the csv file (if false, only the current columns are kept)
        :type keep_original_columns: bool, optional
        :return: dataframe that was written to the csv file
        :rtype: pandas.DataFrame
        """
        if self.recordings is None:
            # logger to add (can not write recordings file as recordings is not initialized)
            return None
        if not skip_validation:
            errors, warnings = self.validate(True, current_metadata=True)
            if len(errors):
                raise ValueError(
                    "Dataset is not validating, use skip_validation to write anyway"
                )

        if keep_discarded:
            recs_to_write = pd.concat(
                [
                    self.recordings.assign(discard="0"),
                    self.discarded_recordings.assign(discard="1"),
                ]
            ).convert_dtypes()
            recs_to_write = recs_to_write.astype(self.recordings.dtypes.to_dict())
        else:
            recs_to_write = self.recordings.assign(discard="0")

        columns = recs_to_write.columns
        recs_to_write.sort_index().to_csv(
            self.path / METADATA_FOLDER / RECORDINGS_CSV, columns=columns, index=False
        )
        return recs_to_write

    def write_children(
        self,
        keep_discarded: bool = True,
        skip_validation=False,
        keep_original_columns: bool = True,
    ) -> pd.DataFrame:
        """
        Write self.children to the children csv file of the dataset.
        !! if `read()` was done with `accumulate` , you may write confidential information in recordings.csv !!

        :param keep_discarded: if True, the lines in the csv that are discarded by the dataset are kept when writing. defaults to True (when False, discarded lines disappear from the dataset)
        :type keep_discarded: bool, optional
        :param skip_validation: if True, writes the recordings without checking if the dataset is valid
        :type skip_validation: bool, optional
        :param keep_original_columns: if True, deleting columns in the recordings dataframe will not result in them disappearing from the csv file (if false, only the current columns are kept)
        :type keep_original_columns: bool, optional
        :return: dataframe that was written to the csv file
        :rtype: pandas.DataFrame
        """
        if self.children is None:
            # logger to add (can not write recordings file as recordings is not initialized)
            return None
        if not skip_validation:
            errors, warnings = self.validate(True, current_metadata=True)
            if len(errors):
                raise ValueError(
                    "Dataset is not validating, use skip_validation to write anyway"
                )

        if keep_discarded:
            chis_to_write = pd.concat(
                [
                    self.children.assign(discard="0"),
                    self.discarded_children.assign(discard="1"),
                ]
            )
            chis_to_write = chis_to_write.astype(self.children.dtypes.to_dict())
        else:
            chis_to_write = self.children.assign(discard="0")

        columns = chis_to_write.columns
        chis_to_write.sort_index().to_csv(
            self.path / METADATA_FOLDER / CHILDREN_CSV, columns=columns, index=False
        )
        return chis_to_write

    def write_profile(self, profile, index) -> pd.DataFrame:
        """
        Write conversion table for a profile

        :param profile: name of the profile to write
        :type profile: str
        :param index: Index to write to the dataset, storing the conversion between raw recordings and converted ones
        :type index: pd.DataFrame
        :return: dataframe that was written to the csv file
        :rtype: pandas.DataFrame
        """
        filename = self.path / CONVERTED_RECORDINGS / profile / RECORDINGS_CSV
        filename.parent.mkdir(parents=True, exist_ok=True)
        if filename.exists() and not os.access(str(filename), os.W_OK):
            logger_project.warning(
                f"Could not write to {filename}. Make sure it is writable"
            )
            return None
        index.sort_index().to_csv(filename, index=False)
        return index

    def validate(
        self,
        ignore_recordings: bool = False,
        profile: str = None,
        accumulate: bool = True,
        current_metadata=False,
        custom_metadata=None,
    ) -> Tuple[List[str], List[str]]:
        """Validate a dataset, returning all errors and warnings.

        :param ignore_recordings: if True, no errors will be returned for missing recordings.
        :type ignore_recordings: bool, optional
        :param profile: profile of recordings to use
        :type profile: str, optional
        :param accumulate: use accumulated metadata (usually confidential metadata if present)
        :type accumulate: bool, optional
        :param current_metadata: validate the currently set metadata, without reacquiring it from the files
        :type current_metadata: bool, optional
        :param custom_metadata: unused, defaults to None
        :type custom_metadata: optional
        :return: A tuple containing the list of errors, and the list of warnings.
        :rtype: tuple[list[str],list[str]]
        """
        self.errors = []
        self.warnings = []

        if profile is not None and profile not in self._get_profiles():
            self.errors.append(f"profile {profile} not found in dataset")

        # check tables, reacquire files, except if we validate on data that has been programmatically changed
        if not current_metadata:
            if not self.loaded or not accumulate:
                self.read(verbose=True, accumulate=accumulate)

            errors, warnings = self.ct.validate()
            self.errors += errors
            self.warnings += warnings

            errors, warnings = self.rt.validate()
            self.errors += errors
            self.warnings += warnings
        else:
            tmp_table = IndexTable(
                "children",
                columns=self.CHILDREN_COLUMNS,
                validator=ChildValidator,
            )
            tmp_table.df = self.children
            errors, warnings = tmp_table.validate()
            self.errors += errors
            self.warnings += warnings

            tmp_table = IndexTable(
                "recordings",
                columns=self.RECORDINGS_COLUMNS,
                validator=RecordingValidator,
            )
            tmp_table.df = self.recordings
            errors, warnings = tmp_table.validate()
            self.errors += errors
            self.warnings += warnings

        exp_values = set(self.children["experiment"].unique()).union(
            set(self.recordings["experiment"].unique())
        )
        if len(exp_values) > 1:
            self.errors.append(
                f"Column <experiment> must be unique across the dataset, in both children.csv and recordings.csv ,"
                f"{len(exp_values)} different values were found: {exp_values}"
            )

        if not ignore_recordings:
            file_columns = [
                (c.name, c.directory)
                for c in self.RECORDINGS_COLUMNS
                if c.filename and c.name in self.recordings.columns
            ]
            for column, directory in file_columns:
                files = set(
                    str(path.relative_to(self.path / directory))
                    for path in (self.path / directory).rglob("*.*")
                )
                missing = self.recordings[~self.recordings[column].isin(files)]
                if missing.shape[0]:
                    self.errors.append(
                        "'{}' values {} in recordings table on lines {} cannot be found in the filesystem.".format(
                            column,
                            sorted(set(missing[column].unique())),
                            sorted(set(missing.index)),
                        )
                    )
                not_indexed = files - (
                    set(self.recordings[column])
                    | set(self.discarded_recordings[column])
                )
                if len(not_indexed):
                    self.warnings.append(
                        "files {} not indexed in {} column".format(
                            not_indexed,
                            column,
                        )
                    )

        missing_childIDs = self.recordings[
            ~self.recordings["child_id"].isin(self.children["child_id"])
        ]
        if missing_childIDs.shape[0]:
            self.errors.append(
                "child_ids {} in recordings table on lines {} cannot be found in the children table.".format(
                    list(missing_childIDs["child_id"].unique()),
                    list(missing_childIDs.index),
                )
            )

        # consistency between dates of birth and recording dates
        if (
            "date_iso" in self.recordings.columns
            and "child_dob" in self.children.columns
        ):
            ages = self.compute_ages(
                recordings=self.recordings,
                children=self.children.drop_duplicates(["child_id"], keep="first"),
            )

            self.errors += [
                f"Age at recording is negative in recordings on line {index} ({age:.1f} months). Check date_iso for that recording and child_dob for the corresponding child."
                for index, age in ages[ages < 0].items()
            ]

        return self.errors, self.warnings

    def get_recording_path(self, recording_filename: str, profile: str = None) -> Path:
        """return the path to a recording

        :param recording_filename: recording filename, as in the metadata
        :type recording_filename: str
        :param profile: name of the conversion profile, defaults to None
        :type profile: str, optional
        :return: path to the recording
        :rtype: pathlib.Path
        """

        if profile:
            converted_filename = self.get_converted_recording_filename(
                profile, recording_filename
            )

            if converted_filename is None:
                return None

            return self.path / CONVERTED_RECORDINGS / profile / converted_filename
        else:
            return self.path / RAW_RECORDINGS / recording_filename

    def get_converted_recording_filename(
        self, profile: str, recording_filename: str
    ) -> str:
        """retrieve the converted filename of a recording under a given ``profile``,
        from its original filename.

        :param profile: recording profile
        :type profile: str
        :param recording_filename: original recording filename, as indexed in the metadata
        :type recording_filename: str
        :return: corresponding converted filename of the recording under this profile
        :rtype: str
        """

        key = (profile, recording_filename)

        if key in self.converted_recordings_hashtable:
            return self.converted_recordings_hashtable[key]

        converted_recordings = pd.read_csv(
            self.path / CONVERTED_RECORDINGS / profile / RECORDINGS_CSV
        )
        converted_recordings.dropna(subset=["converted_filename"], inplace=True)

        self.converted_recordings_hashtable.update(
            {
                (profile, original): converted
                for original, converted in converted_recordings.loc[
                    :, ["original_filename", "converted_filename"]
                ].values
            }
        )

        if key in self.converted_recordings_hashtable:
            return self.converted_recordings_hashtable[key]
        else:
            self.converted_recordings_hashtable[key] = None
            return None

    def recording_from_path(self, path: Path, profile: str = None) -> Optional[str]:
        """Find the recording corresponding to a path inside the raw recordings folder.

        :param path: path to the recording
        :type path: Path
        :param profile: conversion profile (not supported yet), defaults to None
        :type profile: str, optional
        :return: recording filename, or None if the path does not match a recording
        :rtype: Optional[str]
        """
        path = Path(path)
        if profile:
            raise NotImplementedError(
                "cannot recover recording from the path to a converted media yet"
            )
            # media_path = self.path / CONVERTED_RECORDINGS /profile
        else:
            media_path = self.path / RAW_RECORDINGS

        try:
            return str(path.relative_to(media_path))
        except ValueError as e:
            # ValueError is raised when path is not a subpath of media_folder (i.e. rec does not exist)
            return None

    def get_recordings_from_list(
        self, recordings: list, profile: str = None
    ) -> pd.DataFrame:
        """Recover recordings metadata from a list of recordings or path to recordings.

        :param recordings: list of recording names or paths
        :type recordings: list
        :param profile: profile of the recordings the paths point to, defaults to None
        :type profile: str, optional
        :return: matching recordings
        :rtype: pd.DataFrame
        """
        _recordings = self.recordings.copy()
        _recordings = _recordings[
            (~_recordings["recording_filename"].isnull())
            & (_recordings["recording_filename"] != "NA")
        ]

        if recordings is not None:
            # if the user provided paths,
            # transform those paths into recording_filename values
            recordings_from_paths = [
                self.recording_from_path(recording, profile) for recording in recordings
            ]

            if None not in recordings_from_paths:
                recordings = recordings_from_paths

            _recordings = _recordings[
                _recordings["recording_filename"].isin(recordings)
            ]

            if _recordings.shape[0] < len(recordings):
                recs = pd.Series(recordings)
                missing_recs = recs[
                    ~recs.isin(self.recordings["recording_filename"])
                ].tolist()
                # self.recordings[~self.recordings['recording_filename'].isin(recordings)]['recording_filename'].tolist()
                raise ValueError(
                    "recordings {} were not found in the dataset index. Check the names and make sure\
                 they exist in '{}'".format(
                        missing_recs, METADATA_FOLDER / RECORDINGS_CSV
                    )
                )

        return _recordings

    def compute_recordings_duration(self, profile: str = None) -> pd.DataFrame:
        """compute recordings duration

        :param profile: name of the profile of recordings to compute the duration from. If None, raw recordings are used. defaults to None
        :type profile: str, optional
        :return: dataframe of the recordings, with an additional/updated duration columns.
        :rtype: pd.DataFrame
        """
        recordings = self.recordings[["recording_filename"]]

        recordings = recordings.assign(
            duration=recordings["recording_filename"].map(
                lambda f: (
                    get_audio_duration(self.get_recording_path(f, profile))
                    if self.get_recording_path(f, profile) is not None
                    else None
                )
            )
        )
        recordings["duration"].fillna(0, inplace=True)
        recordings["duration"] = (recordings["duration"] * 1000).astype(np.int64)

        return recordings

    def compute_ages(
        self,
        recordings: pd.DataFrame = None,
        children: pd.DataFrame = None,
        age_format: str = "months",
    ) -> pd.Series:
        """Compute the age of the subject child for each recording (in months, as a float)
        and return it as a pandas Series object.

        Example:

        >>> from ChildProject.projects import ChildProject
        >>> project = ChildProject("examples/valid_raw_data")
        >>> project.read()
        >>> project.recordings["age"] = project.compute_ages()
        >>> project.recordings[["child_id", "date_iso", "age"]]
            child_id    date_iso       age
        line
        2            1  2020-04-20  3.613963
        3            1  2020-04-21  3.646817

        :param recordings: custom recordings DataFrame (see :ref:`format-metadata`), otherwise use all project recordings, defaults to None
        :type recordings: pd.DataFrame, optional
        :param children: custom children DataFrame (see :ref:`format-metadata`), otherwise use all project children data, defaults to None
        :type children: pd.DataFrame, optional
        :param age_format: format to use for the output date default is months, choose between ['months','days','weeks', 'years']
        :type age_format: str, optional
        """

        def date_is_valid(date: str, fmt: str) -> bool:
            """Check whether a date matches a format.

            :param date: date to check
            :type date: str
            :param fmt: expected format
            :type fmt: str
            :return: whether the date is valid
            :rtype: bool
            """
            try:
                datetime.datetime.strptime(date, fmt)
            except:
                return False
            return True

        def date_fmt(dt, fmt="months") -> Union[Optional[int], Optional[float]]:
            """Convert a time difference to the requested unit.

            :param dt: time difference
            :type dt: datetime.timedelta
            :param fmt: unit among months, days, weeks and years, defaults to 'months'
            :type fmt: str, optional
            :return: time difference in the requested unit, or None
            :rtype: Union[Optional[int], Optional[float]]
            """
            if dt is not None:
                if fmt == "months":
                    return dt.days / (365.25 / 12)
                elif fmt == "days":
                    return dt.days
                elif fmt == "weeks":
                    return dt.days / 7
                elif fmt == "years":
                    return dt.days / 365.25
                else:
                    raise ValueError("unknown format for age : {}".format(fmt))
            else:
                return None

        if recordings is None:
            recordings = self.recordings.copy()

        if children is None:
            children = self.children.copy()

        assert_dataframe("recordings", recordings)
        assert_dataframe("children", children)

        assert_columns_presence("recordings", recordings, {"date_iso", "child_id"})
        assert_columns_presence("children", children, {"child_dob", "child_id"})

        index = recordings.index
        recordings = recordings.merge(
            children[["child_id", "child_dob"]],
            how="left",
            left_on="child_id",
            right_on="child_id",
        )
        recordings.index = index

        age = (
            recordings[["date_iso", "child_dob"]]
            .apply(
                lambda r: (
                    (
                        datetime.datetime.strptime(r["date_iso"], "%Y-%m-%d")
                        - datetime.datetime.strptime(r["child_dob"], "%Y-%m-%d")
                    )
                    if (
                        date_is_valid(r["child_dob"], "%Y-%m-%d")
                        and date_is_valid(r["date_iso"], "%Y-%m-%d")
                    )
                    else None
                ),
                axis=1,
            )
            .apply(partial(date_fmt, fmt=age_format))
        )

        return age

    def read_documentation(self) -> pd.DataFrame:
        """Read the documentation of the children, recordings and annotations fields.

        :return: documentation of the fields
        :rtype: pd.DataFrame
        """
        docs = ["children", "recordings", "annotations"]

        documentation = []

        for doc in docs:
            path = self.path / DOCUMENTATION / f"{doc}.csv"

            table = IndexTable(f"{doc}-documentation", path, self.DOCUMENTATION_COLUMNS)

            if not path.exists():
                continue

            table.read()
            table.df["table"] = doc
            table.df["table"] = table.df["table"].astype("string")
            documentation.append(table.df)

        documentation = (
            pd.concat(documentation) if len(documentation) else pd.DataFrame()
        )
        return documentation


ChildModel = create_model(
    "ChildModel",
    **{c.name: c.vfield for c in ChildProject.CHILDREN_COLUMNS if c.vfield},
)
RecordingModel = create_model(
    "RecordingModel",
    **{c.name: c.vfield for c in ChildProject.RECORDINGS_COLUMNS if c.vfield},
)

ChildValidator = Pandantic(schema=ChildModel)
RecordingValidator = Pandantic(schema=RecordingModel)
