# Generating LegoCV

Run from the package root with Python 3.9 or newer and Git. The generator uses the Python
standard library and OpenCV's own `modules/python/src2/hdr_parser.py`. It reads the version,
commit and module list from [opencv.conf](../opencv.conf). It shallow-clones the tag into
`local/opencv` on the first run. Use `--source PATH` for an existing clean checkout.
The commit and working files are checked before loading the parser.

```sh
Scripts/generate/generate.py
Scripts/generate/generate.py --check
python3 -m unittest discover -s Scripts/generate/tests
```

The default output covers all 15 configured modules. The most extensive reference cases
are in core and imgproc. Commit the generator, its output, [coverage](Coverage.md)
and [upstream notices](OpenCV-NOTICES.txt) together. The check compares bytes without
rewriting files. It fails on missing, changed and obsolete output.

## What the headers contain

The 15 modules in OpenCV 5.1.0 have 614 wrapped free functions, 1,429 methods including
146 constructors, 184 classes, 288 fields and 246 enums with 1,967 constants. This includes
the unsupported CUDA and viz3d interfaces so each exclusion has a reason. The parser sees
169 argument type spellings, 151 non-void result spellings and 1,078 parameter defaults.

- Numbers, strings, structs, enums, matrices and handles have one conversion in each direction.
  A vector is an array of the element's C representation, recursively for nested lists.
  Strings are counted UTF-8 bytes. Native byte arrays stay bytes. Narrowing to C++ int is checked.
- The parser marks outputs and in/out arguments. Results come first in a labelled tuple,
  followed by output arguments in declaration order. The `into:` form takes the first
  destination and labels the others by name. In/out matrices use Mat's copy-on-write path.
  An arena retains borrowed inputs. C++ releases partial results if a later conversion fails.
- Value types such as Point, Scalar and MatShape are Sendable. Classes keep the OpenCV
  inheritance chain and a cv::Ptr handle. They have no Sendable conformance. FileNode retains
  its storage and detects explicit release or reopen. Writable class fields use throwing get
  and set methods because a throwing Swift property cannot have a setter.
- A free function of cv is a static method of CV. Nested namespaces stay nested under CV.
  Top-level types keep their names unless they collide with Swift, Foundation or SwiftUI,
  in which case they also go under CV, as in CV.Range. A nested Type gets its owner's name
  as a prefix. A required first argument and paired inputs such as src1 and src2 omit labels.
  Overloads that collapse to the same Swift call use the binding alias or an explicit rename.
- Enum cases drop shared prefixes and use lower camel case. Two numbers next to each other
  keep their underscore, as in dict4x4_50. Duplicate values are aliases,
  unrecognised values round-trip through `other(Int)`, and flags use OptionSet. Every
  emitted constant has a C++ static assertion, including dependencies on macros and other enums.
  In the overrides, `unnamed` gives each anonymous group a type named by its first constant.
  Qualify the constant by scope when names repeat. Several groups can share an option set.
  When only C++ can compute a default, nil requests that expression in the wrapper.
- DNN layer parameters, FLANN parameter objects and callbacks such as IStreamReader
  need additional handling. [Coverage.md](Coverage.md) lists the exact omissions and their
  reasons. The 39 OpenCV binding-test helpers in core are internal to the test suite.

## Testing

With the matching OpenCV artifact installed in `Artifacts/`, run the package checks.
ReferenceFixtures is a separate C++ executable linked directly against OpenCV. Its
[generated-API cases](../../Tests/ReferenceFixtures/Generated) are written by hand.
They exercise the conversions independently of the generator. See the [media test notes](../../Tests/Media.md)
for codec support, video backends, hardware limits and fixture comparisons.

```sh
swift run ReferenceFixtures Tests/LegoCVTests/Fixtures
JOBS=6 Scripts/test.sh debug release address
JOBS=6 Scripts/generate/test-all.sh
```

When using an OpenCV archive built with AddressSanitizer, enable the same libc++ container
annotations for the bridge. On Apple Swift 6.4.4, add `-Xcc -U__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`
to `swift test --sanitize address` if the native library uses those annotations.

The all-module test regenerates and builds an isolated, temporary package under `local/`.
To inspect a smaller set without replacing the committed bindings, use the following
command. The generator brings in the distance enum that imgproc needs from geometry.

```sh
Scripts/generate/generate.py --modules core,imgproc --output local/preview
```

## Matrices kept by an object

For each constructor, factory and method taking matrices, the owning module's
`mat_inputs` table records a decision per argument and overload. The same check applies
to a list or value containing matrices. Generation fails on an unreviewed input.
Read the implementation before choosing a rule.

- `borrow` means OpenCV reads the input during the call or makes its own copy.
- `retain` means the object can keep a header for reading. A later Swift write detaches.
  DescriptorMatcher.add is an example.
- `clone` gives the object its own pixels before the call. Use this for possible writes,
  including nominal inputs that OpenCV modifies, such as both features in FaceRecognizerSF.match.
- `inout` requires an actual input/output parameter. The bridge isolates mutable pixels
  before the call and takes independent ownership of any results that an object also keeps.

With OpenCL disabled, Swift also represents `cv::UMat` as `Mat`. The bridge copies pixels
in both directions, including fields and vector elements. Stitching can keep an input
mask or overwrite a result buffer on the next call. A mapped view alone would still
share those pixels. Use `mat_inputs` for free functions too when OpenCV writes through
an input, as in `createLaplacePyr` on signed images.

Matrix property setters always store clones. A getter or method result must stay unchanged
when the next operation changes the object's buffers. The all-module suite checks both
directions with KalmanFilter and checks stored training descriptors with BFMatcher.

## Updating OpenCV

Update the pin one upstream release at a time and use a clean checkout of that tag.
The header reader and model run before either emitter. Keep module-specific exceptions in
`overrides/*.json`. Use `arguments` or `returns` for information lost to int or
InputArray, `modes` for a missing direction, `variants` for valid alternative argument
types and `rename` for an overload. A `vector_int` can carry enum values, for example
image metadata types. `checks` lists C++ conditions for calls that index inputs without
validating them. They run inside the exception boundary after argument conversion.
Use `parameter_names` for unnamed parameters, `field_defaults` for defaults from an
out-of-line constructor and `readonly` for value getters missing C++ `const`.
`value_initializers` adds a native default initializer beside a Swift memberwise
initializer when the public C++ constructor is missing from the wrapped declarations.
The spherical projector has one extra Swift initializer to set the required scale
and camera parameters before mapping a point. It adds no parsed declaration. `omit` requires a C++ default. `exclude` requires
a reason. Review the coverage diff, build both configurations, regenerate the independent
fixtures and rerun the tests. Never patch the generated sources.
