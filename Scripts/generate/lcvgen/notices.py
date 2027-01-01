"""Preserve upstream source notices alongside the adapted Doxygen text."""

import re
from collections import defaultdict


def _notice(text):
    # Keep the copyright holder and year. Do not copy upstream contact addresses.
    text = re.sub(r"[ \t]+<[\w.+-]+@[\w.-]+\.\w+>", "", text)
    if text.startswith("/*M"):
        return text.partition("M*/")[0].rstrip() + "M*/"
    return "\n".join(line.rstrip() for line in text.split("\n\n", 1)[0].splitlines()
                     if line.lstrip().startswith("//"))


class Notices:
    def __init__(self, src, pin, api):
        self.version = pin.version
        self.src = src
        self.headers = {}
        self.modules = {}
        for module in api.generated:
            headers = {c.source.header for c in api.calls[module]}
            headers.update(c.source.header for c in api.classes.values() if c.source.module == module)
            headers.update(v.header for v in api.values.values() if v.module == module)
            enums = {e.source.header: e.source.module for e in api.enums.values() if e.module == module}
            headers.update(enums)
            headers.update(e.header for e, _, _ in api.constants if e.module == module)
            for name in sorted(headers):
                path = f"modules/{enums.get(name, module)}/include/{name}"
                self.modules[path] = module
                self.headers[path] = _notice((src / path).read_text(encoding="utf-8"))

    def preamble(self, module):
        paths = [p for p in self.headers if module is None or self.modules[p] == module]
        lines = [f"// Declarations and documentation adapted for LegoCV from OpenCV {self.version}.",
                 "// See Scripts/generate/OpenCV-NOTICES.txt for the license and upstream notices."]
        lines.extend("// " + path for path in paths)
        notices = sorted({line.strip() for p in paths for line in self.headers[p].splitlines()
                          if re.match(r"//\s*Copyright\b", line, re.I)})
        return "\n".join(lines + notices) + "\n"

    def full(self):
        sections = [f"OpenCV {self.version}. The generator adapts the declarations and documentation for Swift.",
                    (self.src / "COPYRIGHT").read_text().strip(),
                    (self.src / "LICENSE").read_text().rstrip()]
        groups = defaultdict(list)
        for path, notice in self.headers.items():
            groups[notice].append(path)
        for notice, paths in groups.items():
            sections += ["\n".join(paths), notice]
        return "\n\n".join(sections).rstrip() + "\n"
