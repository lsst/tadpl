# -*- python -*-
from lsst.sconsUtils import scripts
# Python-only package
# The package is not in the lsst namespace, so sconsUtils has to be told
# where the version module lives.
scripts.BasicSConstruct(
    "tadpl", versionModuleName="python/%s/version.py", disableCc=True, noCfgFile=True
)
