"""The download links of README.md open the files that the build scripts write.

A link to releases/latest/download works only when the newest release has a file with
exactly that name, so a name that changes in one place breaks the link.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINK = r"https://github\.com/rowanterra/DiGiTerra/releases/latest/download/([^)\s]+)"
WRITTEN_BY = {
    "DiGiTerra-Windows-Setup.exe": ("build/windows_setup.iss", "OutputBaseFilename=DiGiTerra-Windows-Setup\n"),
    "DiGiTerra-Mac-AppleSilicon.dmg": ("build/build_macos_dmg.sh", 'image="dist/DiGiTerra-Mac-$chip.dmg"'),
    "DiGiTerra-Ubuntu.amd64.deb": ("build/build_deb.sh", 'package="dist/DiGiTerra-Ubuntu.amd64.deb"'),
    "DiGiTerra-RedHat.x86_64.rpm": ("build/build_rpm.sh", 'package="dist/DiGiTerra-RedHat.x86_64.rpm"'),
}


def test_the_readme_links_to_the_files_that_the_build_scripts_write():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert sorted(re.findall(LINK, readme)) == sorted(WRITTEN_BY)
    for name, (script, line) in WRITTEN_BY.items():
        assert line in (ROOT / script).read_text(encoding="utf-8"), f"{script} does not write {name}"
