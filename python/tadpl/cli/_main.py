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
from __future__ import annotations

__all__ = ("main",)

import importlib.metadata
import logging
from typing import Any

import click

from ._describe import describe
from ._diagram import diagram
from ._fixtures import fixtures
from ._fuzz import fuzz_masked_image
from ._inspect import inspect
from ._minify import minify
from ._reformat import reformat
from ._schemas import schemas

_LOG = logging.getLogger(__name__)

_COMMAND_ENTRY_POINT_GROUP = "tadpl.cli"
"""Entry point group for commands that other packages add to ``tadpl-admin``.

An entry point loads a callable that takes no arguments and returns the
`click.Command` objects its package provides.
"""


class _PluginGroup(click.Group):
    """A command group that also offers the commands other packages register
    through entry points.

    The entry points are read the first time a command is looked up, not when
    the group is created, so importing this package does not import theirs.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._plugin_commands: dict[str, click.Command] | None = None

    def list_commands(self, ctx: click.Context) -> list[str]:
        # Docstring inherited.
        return sorted({*super().list_commands(ctx), *self._load_plugin_commands()})

    def get_command(self, ctx: click.Context, name: str) -> click.Command | None:
        # Docstring inherited.
        plugin_commands = self._load_plugin_commands()
        return super().get_command(ctx, name) or plugin_commands.get(name)

    def _load_plugin_commands(self) -> dict[str, click.Command]:
        """Return the commands registered through entry points, by name.

        Raises
        ------
        click.ClickException
            Raised if two packages, this one included, provide a command of
            the same name.
        """
        if self._plugin_commands is None:
            providers: dict[str, list[str]] = {name: ["tadpl"] for name in self.commands}
            plugin_commands: dict[str, click.Command] = {}
            for entry_point in importlib.metadata.entry_points(group=_COMMAND_ENTRY_POINT_GROUP):
                try:
                    provided = list(entry_point.load()())
                except Exception as err:
                    _LOG.warning("Could not load commands from %s, skipping: %s", entry_point.value, err)
                    continue
                for command in provided:
                    if command.name is None:
                        raise click.ClickException(f"{entry_point.value} provides a command with no name.")
                    providers.setdefault(command.name, []).append(entry_point.value)
                    plugin_commands[command.name] = command
            duplicates = [
                f"Command {name!r} is provided by {' and '.join(sources)}."
                for name, sources in providers.items()
                if len(sources) > 1
            ]
            if duplicates:
                raise click.ClickException(
                    " ".join(duplicates) + " A command can only be provided by one package."
                )
            self._plugin_commands = plugin_commands
        return self._plugin_commands


@click.group(name="tadpl-admin", cls=_PluginGroup, context_settings={"help_option_names": ["-h", "--help"]})
def main() -> None:
    """Administrative tools for tadpl files."""


main.add_command(describe)
main.add_command(diagram)
main.add_command(fixtures)
main.add_command(inspect)
main.add_command(minify)
main.add_command(reformat)
main.add_command(schemas)
main.add_command(fuzz_masked_image, name="fuzz-masked-image")
