# LegoCV agent instructions

LegoCV makes OpenCV 5 usable from Swift. This repository is **public**. Everything
committed, pushed or written in an issue or pull request can be read by anyone.

## Direction

- **OpenCV:** 5.x only, starting with 5.1.0. Once the port is complete, follow
  upstream releases one at a time, including patch releases, without skipping any.
- **Goal:** a full working port before the first release. Every function and class
  in the OpenCV modules we ship is reachable from Swift, or is on a published list
  of exclusions with the reason.
- **How:** the real OpenCV does the work. A small C layer catches C++ exceptions,
  and a Swift layer on top gives it a native API. Users never write C++ or enable
  C++ interoperability.
- **Platforms:** macOS 15, iOS 18, visionOS 2 and Linux (x86_64 and arm64). Windows
  comes later. Don't add code that makes Windows harder without a reason.
- **Distribution:** Swift Package Manager only. No CocoaPods or Carthage.
- **Branch:** work lands on `feature/opencv-5` through pull requests. `master` keeps
  the 2019 version until the port is ready.

## Public repository rules

- Issues, branches and pull requests for the port are approved. Ask the maintainer
  before pushing to or merging into `master`, tagging, publishing a release or
  binary, or closing someone else's issue or pull request.
- Keep credentials, account names, machine names, private paths, conversation
  links and unpublished plans out of Git, commit messages, issues, pull requests
  and published binaries. OpenCV builds embed source paths, so map or strip them.
- Private notes, build output, logs, experiments and downloaded OpenCV sources
  belong in `local/`, which Git ignores. Use mode `0700` for its directories and
  scripts and `0600` for other files.
- Worktrees belong in `.worktrees/`, which Git also ignores.

## Working environment

- Use the current release of Xcode on a Mac. Build and test Linux in a container
  with the official `swift` image for the same Swift version.
- Build and test from the command line with `swift` and `xcodebuild`. Don't
  depend on Xcode's interface or a signed-in developer account. Pass
  `CODE_SIGNING_ALLOWED=NO` for device builds that only check compilation.
- Put derived data under `local/`, for example `-derivedDataPath local/builds/dd`.
- Don't initialise the `opencv` submodule. It is pinned to a 2019 commit and will be
  removed with the 2019 project. Use a shallow clone of the release tag in `local/`.

## Code

- Use the latest stable Swift, in Swift 6 language mode with complete concurrency
  checking. Keep Apple frameworks such as CoreGraphics behind `#if canImport(…)`, so
  everything else builds on Linux.
- Don't edit generated files by hand. Change the generator and run it again.
- Generated API keeps OpenCV's names, so OpenCV's documentation still applies.
  Hand-written API follows the Swift API Design Guidelines and names the matching
  OpenCV function in its documentation comment, for example `cv::cvtColor`.
- Never declare a public method without an implementation. Leave it out until
  it works and is tested.
- C++ objects are created with `new` and destroyed with `delete`, or held by value
  or in a smart pointer. Never `free()` them, and never keep a pointer to a stack
  object. Keep a pointer into OpenCV's memory only while you also hold the
  `cv::Mat` that owns it.
- A C++ exception must not cross into Swift or Objective-C. Catch it at the
  boundary and report it as an error.
- Keep changes small and follow the style of the file you are in.

## Tests

- Every test passes or fails. Skipped, disabled and conditionally skipped tests
  are not accepted.
- Every public operation has a test that compares its output with a reference made
  by a separate C++ program using the same OpenCV release. Where OpenCV has no
  equivalent, such as `CVPixelBuffer` conversion, use fixed expected values. If
  results may differ, state the tolerance and the reason.
- Code that owns memory has a test that creates and releases it in a loop.
  Run the memory tests with AddressSanitizer as well.
- Fixing a bug starts with a test that fails because of it.
- Measure performance in release builds and report the machine, image size, number
  of runs and spread.

## Git

- Branch names start with a type: `feature/`, `fix/`, `docs/`, `chore/` or
  `refactor/`.
- Merge pull requests with a normal merge commit. Don't squash or rebase them.
- Don't add `Co-Authored-By` or AI attribution lines to commits or pull requests.

## Licences

- LegoCV is under the 3-clause BSD licence. OpenCV 4.5 and later, including 5.x,
  is under Apache 2.0. Keep OpenCV's licence and notices with any binary that
  contains it.
- Code translated from OpenCV is a derived work and stays under the licence of the
  version it came from. Keep its copyright notice in the file, state that it was
  changed, and name the original source file.
- Check the licence of models, cascades and test images before adding them.
