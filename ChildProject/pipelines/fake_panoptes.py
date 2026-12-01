#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 13:19:22 2023

@author: lpeurey

Panoptes dummy classes in order to pass tests when using panoptes
without uploading actual chunks to zooniverse nor giving the credentials
"""
import os
import time

LOCATION_FAIL = "rec01_52_53.mp3"  # precise chunk that would fail because of bad format

TEST_MAX_SUBJECT = (
    5  # when testing the max subjects uploaded error, how many succeed before it occurs
)


class PanoptesAPIException(Exception):
    """Fake Panoptes API exception, for test purposes."""

    pass


class Links:
    """Fake links of a Panoptes object."""

    def add_attr(self, name, value):
        """Set an attribute and return the links.

        :param name: name of the attribute
        :type name: str
        :param value: value of the attribute
        :return: the links
        :rtype: Links
        """
        setattr(self, name, value)
        return self


class Subject:
    """Fake Panoptes subject, failing on purpose in some cases."""

    sub_number = 0
    max_subjects = 10000

    def __init__(self):
        """Create a subject with the next available id."""
        self.id = Subject.sub_number
        Subject.sub_number += 1
        self.links = Links()
        self.links.add_attr("project", "")
        self.metadata = {}

    def add_location(self, path):
        """Set the location of the subject, fail for the planned invalid file.

        :param path: path to the media
        :type path: str
        """
        if LOCATION_FAIL == os.path.basename(path):
            raise PanoptesAPIException(
                "Planned exception for test purposes on an invalid Location"
            )
        self.location = path

    def save(self):
        """Save the subject, fail when the maximum number of subjects is reached."""
        if Subject.sub_number >= Subject.max_subjects:  # fails at ID 5+
            raise PanoptesAPIException(
                "User has uploaded {} subjects of {} maximum".format(
                    Subject.sub_number, Subject.max_subjects
                )
            )

    def find(num):
        """Return a subject with the given id.

        :param num: id of the subject
        :type num: int
        :rtype: Subject
        """
        s = Subject()
        s.id = num
        return s


class SubjectSet:
    """Fake Panoptes subject set, failing on purpose in some cases."""

    ss_n = 0
    add_number = 0

    def __init__(self):
        """Create a subject set with the next available id."""
        self.id = SubjectSet.ss_n
        SubjectSet.ss_n += 1
        self.links = Links()
        self.links.add_attr("project", "")
        self.display_name = ""

    def save(self):
        """Save the subject set."""
        pass

    # panoptes sometimes fails with this command (Stale object)
    # so here we make it fail on a precise list of occurences
    # as well as a precise subject_set despite retries
    def add(self, subjects):
        """Add a subject to the set, fail for some planned additions.

        :param subjects: subject to add
        :type subjects: Subject
        """
        SubjectSet.add_number += 1
        if subjects.id == 35:
            raise PanoptesAPIException("Planned exception for test purposes")

        # Fail for some additions (two in a row as we have 3 retries)
        if SubjectSet.add_number in [2, 25, 26, 30]:
            raise PanoptesAPIException("Planned exception for test purposes")


class Panoptes:
    """Fake Panoptes client."""

    def connect(username, password):
        """Check the test credentials.

        :param username: username
        :type username: str
        :param password: password
        :type password: str
        """
        assert username == "test_username"
        assert password == "test_password"


class Workflow:
    """Fake Panoptes workflow."""

    def __init__(self):
        """Create the test workflow."""
        self.id = "test_wf"
        self.tasks = {"test_task_id": {"answers": [{"label": "test_task_answer"}]}}


class Project:
    """Fake Panoptes project."""

    def __init__(self, ident):
        """Create a project with two subject sets and a workflow.

        :param ident: id of the project
        """
        ss1 = SubjectSet()
        ss1.display_name = "ss1"
        ss2 = SubjectSet()
        ss2.display_name = "ss2"
        wf = Workflow()
        self.links = Links()
        self.links.add_attr("subject_sets", [ss1, ss2])
        self.links.add_attr("workflows", [wf])


class Classification:
    """Fake Panoptes classification."""

    def where(scope, page_size, project_id):
        """Return a single test classification.

        :param scope: scope of the query
        :param page_size: size of the pages
        :param project_id: id of the project
        :rtype: List[Result]
        """
        return [
            Result(
                {
                    "links": {
                        "user": "test_user_id",
                        "subjects": ["000"],
                        "workflow": "test_wf",
                    },
                    "annotations": [{"task": "test_task_id", "value": 0}],
                    "id": "test_id",
                    "raw": "str",
                }
            )
        ]


class Result:
    """Fake result of a Panoptes query."""

    def __init__(self, object):
        """Wrap the raw content of the result.

        :param object: raw content
        :type object: dict
        """
        self.raw = object


def reset_tests():
    """Reset the counters of the fake objects."""
    Subject.sub_number = 0
    SubjectSet.add_number = 0
