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

The 15 modules in OpenCV 5.1.0 have 614 wrapped free functions, 1,458 methods including
147 constructors, 187 classes, 289 fields and 246 enums with 1,967 constants. This includes
the unsupported CUDA and viz3d interfaces so each exclusion has a reason. The parser sees
172 argument type spellings, 155 non-void result spellings and 1,107 parameter defaults.

hdr_parser drops some declarations without a word: what a macro like `HAVE_OPENCV_DNN` hides, and
fields such as `Scalar borderValue = Scalar()`. So `lcvgen/inventory.py` counts the `CV_EXPORTS_W`,
`CV_WRAP` and `CV_PROP` marks on its own, without looking at macros. Generation stops if the parser
returned anything else, and every declaration it returned is generated or listed in the coverage.

- Numbers, strings, structs, enums, matrices and handles have one conversion in each direction.
  A vector is an array of the element's C representation, recursively for nested lists.
  Strings are counted UTF-8 bytes. Native byte arrays stay bytes. Narrowing to C++ int is checked.
- The parser marks outputs and in/out arguments. Results come first in a labelled tuple,
  followed by output arguments in declaration order. The `into:` form takes the first
  destination and labels the others by name. In/out matrices use Mat's copy-on-write path.
  An arena retains borrowed inputs. C++ releases partial results if a later conversion fails.
- When a flag makes OpenCV read an output first, `initial_guesses` names the flag and the outputs.
  The overload with `inout` arguments sets the flag. For example, `detectAndCompute` accepts
  `keypoints: &points` and updates the list to match the descriptors. Without this argument it
  detects the keypoints itself and returns them with the descriptors.
  For boolean solvers, `empty_on_failure` clears the specified matrix outputs when an unseeded
  solve returns false. Seeded calls keep the solver's updates to the caller's vectors.
- A plain `T &` without a mark can be a result, as in `overlapRoi`. Generation stops until someone has
  read the implementation and listed the argument, in `modes` with its direction or in `inputs` when
  OpenCV only reads it. Objects with a handle need no entry, because both sides see the same object.
- Value types such as Point, Scalar and MatShape are Sendable. Classes keep the OpenCV
  inheritance chain and a cv::Ptr handle. They have no Sendable conformance. FileNode retains
  its storage and detects explicit release or reopen. Writable class fields use throwing get
  and set methods because a throwing Swift property cannot have a setter.
- A free function of cv is a static method of CV. Nested namespaces stay nested under CV.
  Top-level types keep their names unless they collide with Swift, Foundation or SwiftUI,
  in which case they also go under CV, as in CV.Range. A nested Type gets its owner's name
  as a prefix. A required first argument and paired inputs such as src1 and src2 omit labels.
  Labels, result names and fields are in lower camel case, such as tryUseGpu for try_use_gpu. Symbols
  such as K, R and P1 stay, because the formulas in the documentation tell R from r. The comments
  name the C++ function, and the overrides use the C++ argument names.
  `parameter_names` gives unnamed arguments and irregular abbreviations a Swift spelling.
  Use the type name as the key to apply the same spelling to a value's stored property.
  Overloads that collapse to the same Swift call use the binding alias or an explicit rename.
- Enum cases drop only the prefixes listed for that enum in `prefixes`. Without an entry they keep
  the whole name, as in `USAC_DEFAULT` → `usacDefault`. Cases use lower camel case. Two numbers next to each other
  keep their underscore, as in dict4x4_50. Duplicate values are aliases,
  unrecognised values round-trip through `other(Int)`, `@nonexhaustive` lets a later release add cases
  without breaking a `switch`. The `enums` table must identify each Swift type as `enum` for single
  choices and parameter keys, or `options` for combinable bits. For example, `ImreadModes` allows
  `[.color, .ignoreOrientation]`, while `ImwriteFlags` is a set of individual parameter keys. Every
  emitted constant has a C++ static assertion, including dependencies on macros and other enums.
  In the overrides, `unnamed` gives each anonymous group a type named by its first constant.
  Qualify the constant by scope when names repeat. Several groups can share an option set.
  `combined` adds the constants of one enum to another when OpenCV takes both in one argument.
  When only C++ can compute a default, nil requests that expression in the wrapper.
- DNN layer parameters, FLANN parameter objects and callbacks such as IStreamReader
  need additional handling. [Coverage.md](Coverage.md) separates redundant C++ overloads from
  missing capabilities. Review the behavior of colliding signatures in `lcvgen/coverage.py`
  when the headers change. The 39 OpenCV binding-test helpers in core are internal to the test suite.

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

Run `Scripts/untested.py geometry calib` (or any list of modules) to run the tests with
coverage and print each uncalled public Swift function and initializer. This counts Swift
overloads and `into:` forms separately. A forwarding call counts as execution. It does
not prove a test checked the result. To reuse SwiftPM’s matching `llvm-cov export` JSON
without rebuilding, pass `--coverage "$(swift test --show-codecov-path)"`.

When using an OpenCV archive built with AddressSanitizer, enable the same libc++ container
annotations for the bridge. On Apple Swift 6.4.4, add `-Xcc -U__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`
to `swift test --sanitize address` if the native library uses those annotations.

The tests read OpenCV's headers a second time with the small reader in `tests/plain.py`, which shares
no code with the generator. They compare enum groups and their constants, including aliases, with
the parser, then count the constants in the C++ assertions and Swift cases. They also compare argument
order, direction, numeric types, defaults, struct fields and what happens to matrices that an object keeps.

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

`mat_layouts` marks matrix inputs whose C++ readers require packed storage. `contiguous` copies
only strided inputs. `triples` also views an N × 1 column of three-channel points as a single row.

## Outputs that OpenCV writes in part

The `into:` form normally shows OpenCV an empty matrix, so a result never depends on the destination's
old shape or pixels. That is wrong for a function that leaves elements alone, such as those outside a
mask or behind a transparent border, or that adds to what is there. Two tables list such outputs:

- `updates`: OpenCV sees the destination. Elements it doesn't write keep their content. If the shape
  or type doesn't fit, and in the form that returns a new matrix, they start as zeros.
  An inout workspace such as `filterSpeckles`'s `buf` can also need this rule when OpenCV grows it.
- `zeroed`: OpenCV creates the output and can return without filling it, as `solve` does for a
  singular matrix. Neither the old content nor uninitialised memory means anything, so they are zeros.

A name can include the argument names to pick one overload. A test lists the other functions with a
mask, border or accumulate flag, whose implementation writes every element. Outputs that OpenCV leaves
untouched as a whole when it finds nothing need no entry. They are empty then.

## Calls that would end the process

OpenCV reads some indices, lists and empty objects without checking them. `checks` lists C++ conditions that
OpenCV assumes, and a false one throws an error before the call. A check keyed by the full argument list takes
precedence over the function-wide checks. `arg_name` is the C argument, `value_name` a converted list or struct
and `instance->object` the object. The shared helpers are in `runtime/lcv_runtime.hpp`.
Module-specific checks use the headers listed in `lcvgen/cpp.py`.

The `state` table tracks information OpenCV does not expose. Each entry names a function or an
overload, just like `checks`. The overload entry takes precedence. Give each phase a list of C++
statements. `let` runs after argument conversion and before checking the preconditions. `before`
runs after the checks and before the call. `after` runs once the call returns normally and the
C results are ready, before ownership passes to Swift. Check `returned` explicitly when a call
can report failure without throwing. Both forms of a call with initial values keep these rules.

Declare zero-initialized fields on the root handle in `ClassInfo.state_fields`. Refer to them as
`instance->field` on methods or `out_result->field` after a factory call. For example, the text
recognizer remembers the beam search prune size when it is set and checks it against the current
vocabulary only at recognition time. Unknown functions, phases, arguments or handle fields stop
generation.

Use `api_notes` to explain a restriction in every Swift overload and in the binding notes in
`Coverage.md`. Each entry has a `text` string and an optional `parameters` table keyed by C++ name
when the header gives an incorrect parameter description.

The checks cover specific empty or mismatched inputs and calls in the wrong order. They do
not validate arbitrary files or guarantee that every OpenCV call terminates.

### Known limits in OpenCV 5.1.0

- Save and load an ANN index with the same vector length and distance metric. Loading checks
  the node layout and indices in one pass. The format has no header identifying the metric,
  so a structurally compatible file can still compute different distances.
- Give iterative fisheye solvers and undistortion a positive epsilon and an iteration limit.
  An epsilon-only criterion with a nonpositive threshold can run indefinitely.
- Keep marker and dictionary sizes, affine sampling steps and denoising windows practical.
  Extreme values, infinities, deeply nested text expressions and incompatible text-expression
  shapes can still exhaust memory or fail in native code.
- Use a consistent contour hierarchy for `drawContours` and a two-dimensional disparity map for
  `validateDisparity`. Malformed dictionaries, curved QR codes near image edges and AprilTag
  refinement on tiny markers can still trigger invalid native reads.
- Prefer `Octree.createWithResolution(_:pointCloud:colors:)` with an N × 3 point matrix.
  The depth-based factory only takes points that are all in one place. OpenCV builds a wrong
  tree for a cloud no larger than 0.5, a resolution as large as its cube, or a point on the far
  face of its cube. The bridge computes the cube first and refuses those. Recreate a tree after
  `clear()` to restore its spatial settings.
- `getBackgroundImage()` of a KNN background model with gray frames can read one byte past the model.
  OpenCV does not use that byte, so the result is right.
- Give a `TextRecognitionModel` one word or character fewer than the network has classes. Greedy
  decoding does not compare the two and reads past the scores if the vocabulary is longer.

## Additional override rules

A `vector_int` can carry enum values, for example image metadata types. Keys in
overrides and checks use the original C++ names. Use `readonly`
for value getters missing C++ `const`.

A variant can set a parameter to `null` to use its C++ default in just that form, with
`$name` to give the Swift overload a distinct name. For example, omitting the scale
pointer from `estimateAffine3D` fixes the scale at one and changes the translation.

- The `empty_on_failure` option of `initial_guesses` discards the unseeded outputs when the solver returns
  false. OpenCV can assign uninitialized temporary pose vectors over a zeroed buffer.
- `mat_layouts` uses `contiguous` for matrix inputs that need packed rows. Only a strided
  view needs a copy. `triples` also views a column of three-channel points as a row
  before OpenCV transposes it. Checks can use the packed matrix as `value_name`.
- `api_notes` adds verified behavior to every Swift overload and the coverage report.
  Use `parameters` with the C++ argument names where the header describes another layout.
- `documentation` replaces a comment that describes another language or calling convention.
  Use the declaration name or its full argument list for one overload. The generator maps
  `@param` names from the header to Swift labels and return values. Type inference and
  deprecation checks still read the original header.
- `required` removes invalid defaults. `defaults` can replace a C++ default that depends
  on another argument, as with the settings for a hash volume.
- `nullable` accepts `nil` for a reviewed matrix input or list of matrices. It keeps
  the label required if another overload handles omission. A list that already defaults
  to empty defaults to `nil` in Swift. Both forms pass an empty list to OpenCV.
- `default_constructors` exposes reviewed public default constructors that lack
  `CV_WRAP` for both classes and value types. Value types retain their Swift
  memberwise initializer. The spherical projector has a separate initializer
  that sets the scale and camera matrices before mapping a point. These extra
  initializers do not change the parsed declaration count.
- A `Ptr_Type?` result allows a documented empty smart pointer.
- `requires_filesystem` makes calls throw `OpenCVError` with `stsNotImplemented` if
  OpenCV was built without filesystem support and would only log a warning.

## Updating OpenCV

Update the pin one upstream release at a time and use a clean checkout of that tag.
The header reader and model run before either emitter. Keep module-specific exceptions in
`overrides/*.json`. Use `arguments` or `returns` for information lost to int or
InputArray. An `int` whose documentation names an enum or one of its constants stops the generator until
`arguments` gives its type, or `int` if it is a number. Use `modes` for a missing direction, `variants` for valid alternative argument
types and `rename` for an overload. `omit` requires a C++ default. The `defaults` table can supply
`noArray()` for an input mask when the implementation accepts an empty matrix but the header
requires an argument. A mask's name alone does not tell us this. A struct field without a default
in the headers stops the generator. Read the C++ constructor and put its value in `field_defaults`, with
null for a field that C++ leaves uninitialised. Unused overrides stop generation, including individual
fields, argument names, ownership rules and enum prefixes. Each `arg_` or `value_` reference in a
check must exist in every overload that uses the check. The C++ compiler checks the expression itself.
`exclude` requires a reason. It also accepts an individual `cv.Enum.CONSTANT`, for example a count
sentinel. Review the coverage diff, build both configurations, regenerate the independent fixtures
and rerun the tests. Never patch the generated sources.
