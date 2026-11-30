from abc import ABC, abstractmethod
import argparse
import datetime
import multiprocessing as mp
import numpy as np
import os, glob
import sys
import pandas as pd
import shutil
import subprocess
from typing import Union, List, Tuple, Optional

if sys.version_info[0] == 3 and sys.version_info[1] >= 11:
    from typing import Self
else:
    from typing_extensions import Self
from yaml import dump
import logging

from ..projects import ChildProject, CONVERTED_RECORDINGS
from .pipeline import Pipeline

from ChildProject import __version__

# Create a logger for the module (file)
logger_annotations = logging.getLogger(__name__)
# messages are propagated to the higher level logger (ChildProject), used in cmdline.py
logger_annotations.propagate = True

pipelines = {}


class AudioProcessor(ABC):
    """Base class of the audio processors, converting recordings into a new profile."""

    MEDIA_TYPES = None

    def __init__(
        self,
        project: ChildProject,
        name: str,
        input_profile: str = None,
        threads: int = 1,
        recordings: Union[str, List[str], pd.DataFrame] = None,
    ):
        """Prepare the processing of the recordings.

        :param project: dataset to process
        :type project: ChildProject
        :param name: name of the output profile
        :type name: str
        :param input_profile: profile to process instead of the raw recordings, defaults to None
        :type input_profile: str, optional
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param recordings: recordings to process, defaults to None (all recordings)
        :type recordings: Union[str, List[str], pd.DataFrame], optional
        """

        self.project = project
        self.name = name
        self.threads = int(threads)
        if self.threads == 0:
            self.threads = mp.cpu_count()
        self.recordings = Pipeline.recordings_from_list(recordings)

        self.input_profile = input_profile

        if self.input_profile:
            input_path = os.path.join(
                self.project.path,
                CONVERTED_RECORDINGS,
                self.input_profile,
            )

            assert os.path.exists(
                input_path
            ), f"provided input profile {input_profile} does not exist"

        self.converted = pd.DataFrame()

    def __init_subclass__(cls, **kwargs):
        """Register the subclass as the processor of its subcommand."""
        super().__init_subclass__(**kwargs)
        pipelines[cls.SUBCOMMAND] = cls

    def output_directory(self) -> str:
        """Return the folder of the output profile.

        :rtype: str
        """
        return os.path.join(
            self.project.path,
            CONVERTED_RECORDINGS,
            self.name,
        )

    def read_metadata(self) -> Optional[pd.DataFrame]:
        """Read the recordings.csv of the output profile.

        :return: metadata of the converted recordings, or None if it does not exist
        :rtype: Optional[pd.DataFrame]
        """
        path = os.path.join(self.output_directory(), "recordings.csv")

        if os.path.exists(path):
            return pd.read_csv(path).set_index(
                ["original_filename", "converted_filename"]
            )
        else:
            return None

    def export_metadata(self) -> str:
        """Write the metadata of the converted recordings in the recordings.csv of the output profile.

        :return: path to the metadata file
        :rtype: str
        """
        path = os.path.join(self.output_directory(), "recordings.csv")

        self.converted.to_csv(path)

        return path

    @abstractmethod
    def process_recording(self, recording):
        """Process a single recording.

        :param recording: recordings index line
        :type recording: pd.Series
        """
        pass

    def process(self, parameters) -> Optional[Self]:
        """Process the recordings and export the metadata of the profile.

        :param parameters: parameters of the processing, saved in the profile
        :type parameters: list
        :return: the processor
        :rtype: Optional[Self]
        """
        recordings_list = self.project.get_recordings_from_list(self.recordings)

        if self.MEDIA_TYPES is not None:
            recordings = recordings_list[
                recordings_list["recording_type"].isin(self.MEDIA_TYPES)
            ]

            if recordings_list.shape[0] > recordings.shape[0]:
                logger_annotations.warning(
                    f"{recordings_list.shape[0] - recordings.shape[0]} recording(s) were "
                    f"skipped because they can't be processed by this pipeline as they do not match the type: "
                    f"{self.MEDIA_TYPES}"
                )
        else:
            recordings = recordings_list

        os.makedirs(name=self.output_directory(), exist_ok=True)

        if self.threads == 1:
            self.converted = [
                self.process_recording(recording)
                for recording in recordings.to_dict("records")
            ]
        else:
            with mp.Pool(processes=self.threads) as pool:
                self.converted = pool.map(
                    self.process_recording, recordings.to_dict("records")
                )

        if not len(self.converted):
            return

        previously_converted = self.read_metadata()
        self.converted = pd.concat(self.converted)

        self.converted.set_index(
            ["original_filename", "converted_filename"], inplace=True
        )
        self.converted = self.converted.assign(parameters=parameters)

        if previously_converted is not None:
            self.converted = pd.concat(
                [
                    previously_converted[
                        ~previously_converted.index.isin(self.converted.index)
                    ],
                    self.converted,
                ]
            )

        self.export_metadata()

        return self

    @staticmethod
    def add_parser(parsers):
        """Add the parser of the processor.

        :param parsers: subparsers to add the parser to
        :type parsers: argparse._SubParsersAction
        """
        pass


class BasicProcessor(AudioProcessor):
    """Processor converting the recordings with ffmpeg to a given format, codec and sampling rate."""

    SUBCOMMAND = "basic"

    def __init__(
        self,
        project: ChildProject,
        name: str,
        format: str,
        codec: str,
        sampling: int,
        threads: int = 1,
        recordings: Union[str, List[str], pd.DataFrame] = None,
        skip_existing: bool = False,
        input_profile: str = None,
    ):
        """Prepare the conversion of the recordings.

        :param project: dataset to process
        :type project: ChildProject
        :param name: name of the output profile
        :type name: str
        :param format: output format (e.g. wav)
        :type format: str
        :param codec: output codec (e.g. pcm_s16le)
        :type codec: str
        :param sampling: output sampling rate
        :type sampling: int
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param recordings: recordings to process, defaults to None (all recordings)
        :type recordings: Union[str, List[str], pd.DataFrame], optional
        :param skip_existing: whether to skip the recordings already converted, defaults to False
        :type skip_existing: bool, optional
        :param input_profile: profile to process instead of the raw recordings, defaults to None
        :type input_profile: str, optional
        """

        super().__init__(
            project,
            name,
            threads=threads,
            recordings=recordings,
            input_profile=input_profile,
        )

        self.format = format
        self.codec = str(codec)
        self.sampling = int(sampling)
        self.skip_existing = bool(skip_existing)

    def process_recording(self, recording) -> pd.DataFrame:
        """Convert a recording with ffmpeg.

        :param recording: recordings index line
        :type recording: pd.Series
        :return: metadata of the conversion
        :rtype: pd.DataFrame
        """
        if recording["recording_filename"] == "NA":
            return pd.DataFrame()

        original_file = str(
            self.project.get_recording_path(
                recording["recording_filename"], self.input_profile
            )
        )
        converted_filename = (
            os.path.splitext(recording["recording_filename"])[0] + "." + self.format
        )

        destination_file = os.path.join(
            self.output_directory(),
            converted_filename,
        )

        os.makedirs(name=os.path.dirname(destination_file), exist_ok=True)

        skip = self.skip_existing and (
            os.path.exists(destination_file) or os.path.islink(destination_file)
        )

        if skip:
            return pd.DataFrame()

        args = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            original_file,
            "-c:a",
            self.codec,
            "-ar",
            str(self.sampling),
        ]

        args.append(destination_file)

        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        (stdout, stderr) = proc.communicate()
        success = proc.returncode == 0

        df = pd.DataFrame(
            [
                {
                    "original_filename": recording["recording_filename"],
                    "converted_filename": converted_filename,
                }
            ]
        )

        if not success:
            logger_annotations.error(stderr)
            df = df.assign(success=False, error=stderr)
            return df
        else:
            df = df.assign(success=True)
            return df

    @staticmethod
    def add_parser(subparsers, subcommand):
        """Add the parser of the basic processor.

        :param subparsers: subparsers to add the parser to
        :type subparsers: argparse._SubParsersAction
        :param subcommand: name of the subcommand
        :type subcommand: str
        """
        parser = subparsers.add_parser(subcommand, help="basic audio conversion")
        parser.add_argument("name", help="name of the export profile")

        parser.add_argument("--format", help="audio format (e.g. wav)", required=True)
        parser.add_argument(
            "--codec", help="audio codec (e.g. pcm_s16le)", required=True
        )
        parser.add_argument(
            "--sampling",
            help="sampling frequency (e.g. 16000)",
            required=True,
            type=int,
        )

        parser.add_argument(
            "--skip-existing",
            dest="skip_existing",
            required=False,
            default=False,
            action="store_true",
        )
        parser.add_argument(
            "--recordings",
            help="list of recordings to process, separated by whitespaces; only values of 'recording_filename' present in the metadata are supported.",
            default=None,
            nargs="+",
        )


class VettingProcessor(AudioProcessor):
    """Processor muting given segments of the recordings."""

    SUBCOMMAND = "vetting"
    MEDIA_TYPES = ["audio"]

    def __init__(
        self,
        project: ChildProject,
        name: str,
        segments_path: str,
        threads: int = 1,
        recordings: Union[str, List[str], pd.DataFrame] = None,
        input_profile: str = None,
    ):
        """Prepare the vetting of the recordings.

        :param project: dataset to process
        :type project: ChildProject
        :param name: name of the output profile
        :type name: str
        :param segments_path: path to the csv file of the segments to mute
        :type segments_path: str
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param recordings: recordings to process, defaults to None (all recordings)
        :type recordings: Union[str, List[str], pd.DataFrame], optional
        :param input_profile: profile to process instead of the raw recordings, defaults to None
        :type input_profile: str, optional
        """

        super().__init__(
            project,
            name,
            threads=threads,
            recordings=recordings,
            input_profile=input_profile,
        )
        self.segments = pd.read_csv(segments_path)

    def process_recording(self, recording) -> pd.DataFrame:
        """Mute the segments of a recording and write the result as a wav file.

        :param recording: recordings index line
        :type recording: pd.Series
        :return: metadata of the conversion
        :rtype: pd.DataFrame
        """
        import librosa
        import soundfile

        original_file = self.project.get_recording_path(
            recording["recording_filename"], self.input_profile
        )

        destination_file = os.path.join(
            self.output_directory(),
            os.path.splitext(recording["recording_filename"])[0] + ".wav",
        )

        os.makedirs(name=os.path.dirname(destination_file), exist_ok=True)

        vettoed_segments = self.segments[
            self.segments["recording_filename"] == recording["recording_filename"]
        ]

        signal, sr = librosa.load(original_file, sr=None, mono=False)

        onsets = librosa.time_to_samples(
            times=vettoed_segments["segment_onset"].values / 1000, sr=sr
        )
        offsets = librosa.time_to_samples(
            times=vettoed_segments["segment_offset"].values / 1000, sr=sr
        )

        if signal.ndim == 1:
            for i in range(len(onsets)):
                signal[onsets[i] : offsets[i]] = 0

            soundfile.write(destination_file, signal, samplerate=sr)
        else:
            for i in range(len(onsets)):
                signal[:, onsets[i] : offsets[i]] = 0

            soundfile.write(destination_file, np.transpose(signal), samplerate=sr)

        return pd.DataFrame(
            [
                {
                    "original_filename": recording["recording_filename"],
                    "converted_filename": os.path.splitext(
                        recording["recording_filename"]
                    )[0]
                    + ".wav",
                    "success": True,
                }
            ]
        )

    @staticmethod
    def add_parser(subparsers, subcommand):
        """Add the parser of the vetting processor.

        :param subparsers: subparsers to add the parser to
        :type subparsers: argparse._SubParsersAction
        :param subcommand: name of the subcommand
        :type subcommand: str
        """
        parser = subparsers.add_parser(subcommand, help="vetting")
        parser.add_argument("name", help="name of the export profile")

        parser.add_argument(
            "--segments-path",
            help="path to the CSV dataframe containing the segments to be vetted",
            required=True,
        )
        parser.add_argument(
            "--recordings",
            help="list of recordings to process, separated by commas; only values of 'recording_filename' present in the metadata are supported.",
            default=None,
            nargs="+",
        )


class ChannelMapper(AudioProcessor):
    """Processor mixing the channels of the recordings with given weights."""

    SUBCOMMAND = "channel-mapping"
    MEDIA_TYPES = ["audio"]

    def __init__(
        self,
        project: ChildProject,
        name: str,
        channels: list,
        threads: int = 1,
        recordings: Union[str, List[str], pd.DataFrame] = None,
        input_profile: str = None,
    ):
        """Prepare the channel mapping of the recordings.

        :param project: dataset to process
        :type project: ChildProject
        :param name: name of the output profile
        :type name: str
        :param channels: comma separated weights of the input channels, for each output channel
        :type channels: list
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param recordings: recordings to process, defaults to None (all recordings)
        :type recordings: Union[str, List[str], pd.DataFrame], optional
        :param input_profile: profile to process instead of the raw recordings, defaults to None
        :type input_profile: str, optional
        """

        super().__init__(
            project,
            name,
            threads=threads,
            recordings=recordings,
            input_profile=input_profile,
        )

        self.channels = [list(map(float, channel.split(","))) for channel in channels]

        self.channels = np.array(self.channels)

    def process_recording(self, recording) -> pd.DataFrame:
        """Mix the channels of a recording and write the result as a wav file.

        :param recording: recordings index line
        :type recording: pd.Series
        :return: metadata of the conversion
        :rtype: pd.DataFrame
        """
        import librosa
        import soundfile

        original_file = self.project.get_recording_path(
            recording["recording_filename"], self.input_profile
        )

        destination_file = os.path.join(
            self.output_directory(),
            os.path.splitext(recording["recording_filename"])[0] + ".wav",
        )

        os.makedirs(name=os.path.dirname(destination_file), exist_ok=True)

        df = pd.DataFrame(
            [
                {
                    "original_filename": recording["recording_filename"],
                    "converted_filename": os.path.splitext(
                        recording["recording_filename"]
                    )[0]
                    + ".wav",
                }
            ]
        )

        signal, sr = librosa.load(original_file, sr=None, mono=False)

        if len(signal.shape) < 2:
            channel_count = 1
            signal = (signal,)
        else:
            channel_count = signal.shape[0]

        if self.channels.shape[1] != channel_count:
            logger_annotations.error(
                "skipping '%s' due to channel mismatch (expected %d channels, got %d)",
                recording["recording_filename"],
                self.channels.shape[1],
                channel_count,
            )

            return df.assign(success=False)

        output = np.matmul(self.channels, signal)
        soundfile.write(destination_file, np.transpose(output), samplerate=sr)

        return df.assign(success=True)

    @staticmethod
    def add_parser(subparsers, subcommand):
        """Add the parser of the channel mapping processor.

        :param subparsers: subparsers to add the parser to
        :type subparsers: argparse._SubParsersAction
        :param subcommand: name of the subcommand
        :type subcommand: str
        """
        parser = subparsers.add_parser(subcommand, help="channel mapping")
        parser.add_argument("name", help="name of the export profile")

        parser.add_argument(
            "--channels",
            help="lists of weigths for each channel",
            nargs="+",
            required=True,
        )
        parser.add_argument(
            "--recordings",
            help="list of recordings to process, separated by commas; only values of 'recording_filename' present in the metadata are supported.",
            default=None,
            nargs="+",
        )


class AudioStandard(AudioProcessor):
    """Processor converting the recordings to the standard profile (16 kHz pcm_s16le wav)."""

    SUBCOMMAND = "standard"

    def __init__(
        self,
        project: ChildProject,
        threads: int = 1,
        recordings: Union[str, List[str], pd.DataFrame] = None,
        skip_existing: bool = False,
        input_profile: str = None,
    ):
        """Prepare the standard conversion of the recordings.

        :param project: dataset to process
        :type project: ChildProject
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param recordings: recordings to process, defaults to None (all recordings)
        :type recordings: Union[str, List[str], pd.DataFrame], optional
        :param skip_existing: whether to skip the recordings already converted, defaults to False
        :type skip_existing: bool, optional
        :param input_profile: profile to process instead of the raw recordings, defaults to None
        :type input_profile: str, optional
        """

        super().__init__(
            project,
            name="standard",
            threads=threads,
            recordings=recordings,
            input_profile=input_profile,
        )

        self.format = "wav"
        self.codec = "pcm_s16le"
        self.sampling = "16000"
        self.skip_existing = bool(skip_existing)

    def process_recording(self, recording) -> pd.DataFrame:
        """Convert a recording to the standard profile with ffmpeg.

        :param recording: recordings index line
        :type recording: pd.Series
        :return: metadata of the conversion
        :rtype: pd.DataFrame
        """
        if recording["recording_filename"] == "NA":
            return pd.DataFrame()

        original_file = str(
            self.project.get_recording_path(
                recording["recording_filename"], self.input_profile
            )
        )
        converted_filename = (
            os.path.splitext(recording["recording_filename"])[0] + "." + self.format
        )

        destination_file = os.path.join(
            self.output_directory(),
            converted_filename,
        )

        os.makedirs(name=os.path.dirname(destination_file), exist_ok=True)

        skip = self.skip_existing and (
            os.path.exists(destination_file) or os.path.islink(destination_file)
        )

        if skip:
            return pd.DataFrame()

        args = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            original_file,
            "-c:a",
            self.codec,
            "-ar",
            str(self.sampling),
            "-af",
            "pan=mono| c0=c0",
        ]

        args.append(destination_file)

        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        (stdout, stderr) = proc.communicate()
        success = proc.returncode == 0

        df = pd.DataFrame(
            [
                {
                    "original_filename": recording["recording_filename"],
                    "converted_filename": converted_filename,
                }
            ]
        )

        if not success:
            logger_annotations.error(stderr)
            df = df.assign(success="False", error=stderr)
            return df
        else:
            df = df.assign(success="True")
            return df

    @staticmethod
    def add_parser(subparsers, subcommand):
        """Add the parser of the standard processor.

        :param subparsers: subparsers to add the parser to
        :type subparsers: argparse._SubParsersAction
        :param subcommand: name of the subcommand
        :type subcommand: str
        """
        parser = subparsers.add_parser(subcommand, help="standard audio conversion")

        parser.add_argument(
            "--skip-existing",
            dest="skip_existing",
            required=False,
            default=False,
            action="store_true",
        )
        parser.add_argument(
            "--recordings",
            help="list of recordings to process, separated by whitespaces; only values of 'recording_filename' present in the metadata are supported.",
            default=None,
            nargs="+",
        )


class AudioProcessingPipeline(Pipeline):
    """Pipeline running an audio processor on a dataset."""

    def __init__(self):
        """Create the pipeline."""
        pass

    def run(
        self,
        path: str,
        processor: str,
        threads: int = 1,
        func=None,
        **kwargs,
    ) -> Tuple[str, str]:
        """Process the recordings of a dataset with the given processor.

        :param path: path to the dataset
        :type path: str
        :param processor: name of the processor to use
        :type processor: str
        :param threads: number of threads to use (0 uses all cores), defaults to 1
        :type threads: int, optional
        :param func: unused, defaults to None
        :param kwargs: arguments passed to the processor
        :return: paths to the metadata of the profile and to the parameters file
        :rtype: Tuple[str, str]
        """
        parameters = locals()
        parameters = [
            {key: parameters[key]}
            for key in parameters
            if key not in ["self", "kwargs"]
        ]
        parameters.extend([{key: kwargs[key]} for key in kwargs])

        date = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.project = ChildProject(path)
        self.project.read()

        if processor not in pipelines:
            raise NotImplementedError(f"invalid pipeline '{processor}'")

        proc = pipelines[processor](self.project, threads=threads, **kwargs)
        proc.process(f"parameters_{date}.yml")

        logger_annotations.info(
            "Exported audio to %s",
            proc.output_directory(),
        )

        parameters_path = os.path.join(
            proc.output_directory(), f"parameters_{date}.yml"
        )
        dump(
            {
                "parameters": parameters,
                "package_version": __version__,
                "date": date,
            },
            open(parameters_path, "w+"),
        )

        logger_annotations.info(
            "exported processor parameters to %s",
            parameters_path,
        )

        return os.path.join(proc.output_directory(), "recordings.csv"), parameters_path

    @staticmethod
    def setup_parser(parser):
        """Add the arguments of the audio processing pipeline to a parser.

        :param parser: parser of the command
        :type parser: argparse.ArgumentParser
        """
        parser.add_argument("path", help="path to the dataset")
        # parser.add_argument("name", help="name of the export profile")

        subparsers = parser.add_subparsers(help="processor", dest="processor")
        for pipeline in pipelines:
            pipelines[pipeline].add_parser(subparsers, pipeline)

        parser.add_argument(
            "--threads",
            help="amount of threads running conversions in parallel (0 = uses all available cores)",
            required=False,
            default=1,
            type=int,
        )

        parser.add_argument(
            "--input-profile",
            help="profile of input recordings (process raw recordings by default)",
            default=None,
        )
