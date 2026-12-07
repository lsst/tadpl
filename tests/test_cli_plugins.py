# This file is part of tadpl.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.

"""Tests for the commands that other packages add to ``tadpl-admin``."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import click
import pytest
from click.testing import CliRunner

from tadpl.cli import main


@click.command(name="greet")
@click.argument("name")
def _greet(name: str) -> None:
    """Greet someone."""
    click.echo(f"Hello, {name}.")


@click.command(name="wave")
def _wave() -> None:
    """Wave at nobody in particular."""
    click.echo("o/")


@click.command(name="inspect")
def _inspect_impostor() -> None:
    """Pretend to be a command that this package already has."""


class _FakeEntryPoint:
    """Stand-in for an entry point in the ``tadpl.cli`` group."""

    def __init__(self, value: str, provider: Callable[[], Any] | Exception) -> None:
        self.value = value
        self._provider = provider

    def load(self) -> Callable[[], Any]:
        if isinstance(self._provider, Exception):
            raise self._provider
        return self._provider


@pytest.fixture(autouse=True)
def _forget_loaded_plugins() -> Iterator[None]:
    """Stop commands loaded for one test from being seen by another."""
    main._plugin_commands = None
    yield
    main._plugin_commands = None


def _patch_entry_points(*entry_points: _FakeEntryPoint) -> Any:
    """Return a patch that registers the given command providers."""
    return mock.patch("importlib.metadata.entry_points", return_value=list(entry_points))


def test_plugin_commands_are_listed_and_run() -> None:
    """Verify commands from an entry point are listed beside this package's
    own, and can be run.
    """
    plugin = _FakeEntryPoint("some.package.cli:get_commands", lambda: [_greet, _wave])
    runner = CliRunner()
    with _patch_entry_points(plugin) as entry_points:
        listing = runner.invoke(main, ["--help"])
        result = runner.invoke(main, ["greet", "world"])
    assert listing.exit_code == 0, listing.output
    assert "greet" in listing.output
    assert "Greet someone." in listing.output
    assert "wave" in listing.output
    assert "inspect" in listing.output
    assert result.exit_code == 0, result.output
    assert result.output == "Hello, world.\n"
    entry_points.assert_called_once_with(group="tadpl.cli")


def test_entry_points_are_not_read_until_a_command_is_needed() -> None:
    """Verify nothing is loaded from entry points just because the command
    group exists.
    """
    with _patch_entry_points() as entry_points:
        assert main.name == "tadpl-admin"
    entry_points.assert_not_called()


def test_plugin_command_that_duplicates_a_builtin_is_an_error() -> None:
    """Verify a plugin cannot replace one of this package's commands, even
    when a different command is the one being run.
    """
    plugin = _FakeEntryPoint("some.package.cli:get_commands", lambda: [_inspect_impostor])
    runner = CliRunner()
    with _patch_entry_points(plugin):
        listing = runner.invoke(main, ["--help"])
        result = runner.invoke(main, ["schemas", "--help"])
    for outcome in (listing, result):
        assert outcome.exit_code != 0
        assert "'inspect'" in outcome.output
        assert "some.package.cli:get_commands" in outcome.output
        assert "tadpl" in outcome.output


def test_two_plugins_with_the_same_command_is_an_error() -> None:
    """Verify two packages providing a command of the same name is reported
    with both of their names.
    """
    first = _FakeEntryPoint("first.package:get_commands", lambda: [_greet])
    second = _FakeEntryPoint("second.package:get_commands", lambda: [_greet, _wave])
    with _patch_entry_points(first, second):
        result = CliRunner().invoke(main, ["wave"])
    assert result.exit_code != 0
    assert "'greet'" in result.output
    assert "first.package:get_commands" in result.output
    assert "second.package:get_commands" in result.output


def test_plugin_that_cannot_be_loaded_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    """Verify a plugin that fails to import is reported and does not stop the
    other commands from working.
    """
    broken = _FakeEntryPoint("broken.package:get_commands", ImportError("no such module"))
    working = _FakeEntryPoint("some.package.cli:get_commands", lambda: [_wave])
    with _patch_entry_points(broken, working), caplog.at_level(logging.WARNING, logger="tadpl.cli"):
        result = CliRunner().invoke(main, ["wave"])
    assert result.exit_code == 0, result.output
    assert result.output == "o/\n"
    assert "broken.package:get_commands" in caplog.text
    assert "no such module" in caplog.text


def test_unknown_command_is_still_rejected() -> None:
    """Verify a name that neither this package nor a plugin provides is an
    ordinary usage error.
    """
    plugin = _FakeEntryPoint("some.package.cli:get_commands", lambda: [_wave])
    with _patch_entry_points(plugin):
        result = CliRunner().invoke(main, ["no-such-command"])
    assert result.exit_code != 0
    assert "No such command" in result.output
