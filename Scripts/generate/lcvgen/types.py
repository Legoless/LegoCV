"""How each C++ type crosses the C layer and what it is called in Swift."""

import re
from dataclasses import dataclass, field


class Unsupported(Exception):
    """A declaration cannot be generated. The message is the reason."""


@dataclass
class Type:
    kind: str          # number, text, enum, depth, mattype, mat, list, value, object, pointer, floatref
    cpp: str           # the C++ type of a local variable
    c: str             # the type in the C header
    swift: str         # the public Swift type
    swift_c: str       # the C type as Swift sees it
    plain: bool = True      # crosses without the arena (no memory of its own)
    throws: bool = False    # converting to C can fail
    element: object = None  # of a list
    of: object = None       # the Enum, Value or ClassInfo behind the type
    as_int: bool = False    # an enum whose C++ argument is declared as int

    @property
    def is_mat(self):
        return self.kind == "mat"

    @property
    def is_mat_list(self):
        return self.kind == "list" and self.element.kind == "mat"

    @property
    def contains_mat(self):
        if self.kind == "value":
            return any(f.type.contains_mat for f in self.of.fields)
        return self.is_mat or (self.kind == "list" and self.element.contains_mat)

    def lower(self, value):
        """Swift expression for the C value of a Swift value."""
        if self.kind == "floatref":
            return value
        if self.kind == "number":
            if self.swift == "Bool" and self.cpp == "int":
                return f"Int32({value} ? 1 : 0)"
            return {"int32_t": f"{value}.c", "size_t": f"{value}.size",
                    "int64_t": value}.get(self.c, value)
        if self.kind in ("enum", "depth", "mattype"):
            return f"{value}.c"
        if self.kind in ("mat", "object", "pointer"):
            return f"{value}.handle"
        if self.kind == "value" and self.plain:
            return f"{value}.c"
        return f"arena.lower({value})"

    def lift(self, value):
        """Swift expression for the Swift value of an owned C value, and whether it can throw."""
        if self.kind == "number":
            if self.swift == "Bool" and self.cpp == "int":
                return f"{value} != 0", False
            return (value if self.swift_c == self.swift else f"{self.swift}({value})"), False
        if self.kind == "enum":
            return f"{self.swift}(rawValue: Int({value}))", False
        if self.kind == "depth":
            return f"Mat.Depth?.lift({value})" if self.swift.endswith("?") else f"Mat.Depth(lcv_depth(rawValue: {value}))", False
        if self.kind == "value" and (self.plain or self.of.style == "handwritten"):
            return f"{self.swift}.lift({value})", False
        if self.kind in ("number", "enum", "value", "text", "list", "object", "pointer", "mat"):
            return f"{self.swift}.lift({value})", True
        raise Unsupported(f"no way to return {self.cpp}")

    @property
    def zero(self):
        return "unsafe OpaquePointer?.none" if self.swift_c == "OpaquePointer?" else f"{self.swift_c}()"


_NUMBERS = {
    "int": ("int", "int32_t", "Int", "Int32", True),
    "unsigned": ("unsigned", "uint32_t", "UInt32", "UInt32", False),
    "size_t": ("size_t", "size_t", "Int", "Int", True),
    "int64": ("int64_t", "int64_t", "Int64", "Int64", False),
    "bool": ("bool", "bool", "Bool", "Bool", False),
    "float": ("float", "float", "Float", "Float", False),
    "double": ("double", "double", "Double", "Double", False),
    "uchar": ("uchar", "uint8_t", "UInt8", "UInt8", False),
    "char": ("char", "uint8_t", "UInt8", "UInt8", False),
}

_ALIASES = {
    "string": "String", "c_string": "String", "std_string": "String", "int64_t": "int64", "long long": "int64",
    "uint8_t": "uchar", "unsigned char": "uchar", "int32_t": "int", "unsigned int": "unsigned",
    "FeatureDetector": "Feature2D", "DescriptorExtractor": "Feature2D",
}


def number(name):
    cpp, c, swift, swift_c, throws = _NUMBERS[name]
    return Type("number", cpp, c, swift, swift_c, throws=throws)


def text(cpp="std::string", swift="String"):
    return Type("text", cpp, "lcv_array", swift, "lcv_array", plain=False, throws=True)


def mat(name):
    return Type("mat", "cv::" + name, "lcv_mat *", "Mat", "OpaquePointer?")


def array(element):
    return Type("list", f"std::vector<{element.cpp}>", "lcv_array", f"[{element.swift}]", "lcv_array",
                plain=False, throws=True, element=element)


def depth(optional):
    return Type("depth", "int", "int32_t", "Mat.Depth?" if optional else "Mat.Depth", "Int32")


def mat_type():
    return Type("mattype", "int", "lcv_type", "MatType", "lcv_type", throws=True)


@dataclass
class EnumInfo:
    source: object            # headers.Enum
    swift: str
    options: bool
    module: str              # where to emit it if a different module needs the enum
    cases: list = field(default_factory=list)      # (swift name, value, [headers.Constant])
    by_constant: dict = field(default_factory=dict)

    @property
    def cpp(self):
        return self.source.name.replace(".", "::")

    def type(self, as_int=False):
        return Type("enum", "int" if as_int else self.cpp, "int32_t", self.swift, "Int32",
                    throws=True, of=self, as_int=as_int)


@dataclass
class ValueField:
    name: str
    type: Type
    access: str               # C++ expression after the object, for example ".x" or "[0]"
    doc: str = ""


@dataclass
class ValueInfo:
    """A C++ struct that is a plain Swift struct."""
    name: str                 # dotted C++ name
    cpp: str
    swift: str
    c: str
    module: str
    header: str
    fields: list = field(default_factory=list)
    doc: str = ""
    style: str = "wrapped"    # wrapped, memberwise, vector, matrix or handwritten
    shape: tuple = ()
    plain: bool = True
    source: object = None
    functions: list = field(default_factory=list)

    def type(self):
        return Type("value", self.cpp, self.c, self.swift, self.c, plain=self.plain, throws=True, of=self)


@dataclass
class ClassInfo:
    """A C++ class that is a Swift class around a handle."""
    source: object            # headers.Class
    swift: str
    base: object = None
    functions: list = field(default_factory=list)
    derived: bool = False
    keeps_alive: bool = False

    @property
    def cpp(self):
        return self.source.name.replace(".", "::")

    @property
    def root(self):
        return self.base.root if self.base else self

    @property
    def handle(self):
        return c_name(self.root.source.module, self.root.source.name)

    @property
    def state_fields(self):
        """C++ fields shared by the classes that use this root handle."""
        return {
            "cv.Algorithm": {"modelSize": "int", "frameSize": "cv::Size", "frameType": "int",
                             "modelReady": "bool"},
            "cv.ANNIndex": {"dimension": "int", "metric": "int"},
            "cv.dnn.Model": {"vocPruneSize": "int"},
            "cv.Octree": {"points": "size_t", "origin": "cv::Point3f", "resolution": "double", "depth": "int"},
            "cv.Odometry": {"type": "cv::OdometryType", "algorithm": "cv::OdometryAlgoType", "levels": "size_t",
                            "gradients": "size_t"},
            "cv.Stitcher": {"hasTransform": "bool", "hasSeams": "bool", "sizes": "std::vector<cv::Size>"},
            "cv.Tracker": {"initialized": "bool", "hasScore": "bool"},
            "cv.Volume": {"colored": "bool"},
            "cv.VideoWriter": {"input": "lcv::WriterInput"},
            "cv.detail.Blender": {"prepared": "cv::Rect"},
            "cv.detail.Estimator": {"suppliedFocals": "bool"},
            "cv.segmentation.IntelligentScissorsMB": {"bounds": "cv::Rect"},
        }.get(self.root.source.name, {})

    def type(self, pointer=False):
        return Type("pointer" if pointer else "object", f"cv::Ptr<{self.cpp}>" if pointer else self.cpp,
                    f"{self.handle} *", self.swift, "OpaquePointer?", of=self)


def c_name(module, dotted):
    """cv.aruco.Board of objdetect -> lcv_objdetect_aruco_Board."""
    path = re.sub(r"^cv\.", "", dotted)
    return "lcv_" + module + "_" + re.sub(r"\W+", "_", path).strip("_")
