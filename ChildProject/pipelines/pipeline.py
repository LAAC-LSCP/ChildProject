from abc import ABC, abstractmethod
import pandas as pd


class Pipeline(ABC):
    """Base class of the pipelines."""

    def __init__(self):
        """Create the pipeline."""
        pass

    def check_setup(self):
        """Check that the pipeline can run."""
        pass

    def setup(self):
        """Prepare the pipeline before running it."""
        pass

    @abstractmethod
    def run(self, **kwargs):
        """Run the pipeline."""
        pass

    @staticmethod
    def setup_pipeline(parser):
        """Add the arguments of the pipeline to a parser.

        :param parser: parser of the command
        :type parser: argparse.ArgumentParser
        """
        pass

    @staticmethod
    def recordings_from_list(recordings) -> pd.DataFrame:
        """Get a list of unique recordings from a dataframe, a series, a list or a path to a csv file.

        :param recordings: recordings, or path to a csv file with a recording_filename column
        :type recordings: Union[pd.DataFrame, pd.Series, list, str]
        :return: unique recording filenames, or None if recordings is None
        :rtype: list
        """
        from os.path import exists

        if recordings is None:
            df = None
        elif isinstance(recordings, pd.DataFrame):
            if "recording_filename" not in recordings.columns:
                raise ValueError(
                    "recordings dataframe is missing a 'recording_filename' column"
                )
            df = recordings["recording_filename"].tolist()
        elif isinstance(recordings, pd.Series):
            df = recordings.tolist()
        elif isinstance(recordings, list):
            df = recordings
        else:
            if not exists(recordings):
                raise ValueError(
                    "'recordings' is neither a pandas dataframe,"
                    "nor a list or a path to an existing dataframe."
                )

            df = pd.read_csv(recordings)
            if "recording_filename" not in df.columns:
                raise ValueError(
                    f"'{recordings}' is missing a 'recording_filename' column"
                )
            df = df["recording_filename"].tolist()

        if df is not None:
            df = list(set(df))

        return df
