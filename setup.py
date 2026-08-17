import multiprocessing
import os
import platform
import subprocess
import sys
from multiprocessing import cpu_count
import numpy as np

from setuptools import Extension, setup

CYTHON = platform.python_implementation() == "CPython"
ROOT_DIR = "pyboy"
DEBUG = bool(os.getenv("GITHUB_ACTIONS"))

# Build the C sources sitting next to each module instead of running Cython.
#
# Cython's output is deterministic given a source tree and a set of compiler
# directives, so it does not have to be produced by this build: a packager, a
# reproducible-build pipeline, or anyone who needs to inspect or post-process
# the generated C can run Cython once, keep the result, and compile that. This
# switch is also the only way to be *sure* which C was compiled — with the
# generated files present but a `cythonize()` call still in the build, whether
# they are regenerated comes down to file timestamps.
#
# Every module must have its C alongside it; a missing one is an error rather
# than a silent fall-back to running Cython, so a half-generated tree cannot
# quietly produce a mixed build.
USE_PREGENERATED_C = bool(os.getenv("PYBOY_USE_PREGENERATED_C"))

# Compiler directives Cython is invoked with. Named here rather than inline so
# that a pre-generation step can be given the same set — the generated C only
# matches this build if the directives do.
COMPILER_DIRECTIVES = {
    "boundscheck": False,
    "cdivision": True,
    "cdivision_warnings": False,
    "infer_types": True,
    "initializedcheck": False,
    "nonecheck": False,
    "overflowcheck": False,
    # "profile" : True,
    "wraparound": False,
    "legacy_implicit_noexcept": True,
}
LANGUAGE_LEVEL = 3

# Cross-compile for iOS. Set to "iphonesimulator" or "iphoneos" to activate;
# with it unset this build is unchanged.
IOS_BUILD_PLATFORM = os.getenv("IOS_BUILD_PLATFORM")
IOS_MIN_VERSION = "16.0"

if not CYTHON:
    setup()
    exit(0)

from Cython.Build import cythonize  # noqa
from Cython.Distutils import build_ext as _build_ext  # noqa

# NOTE: this build used to monkeypatch Cython's private ``Errors.error`` to
# swallow "Python object cannot be passed as a varargs parameter", which is
# what the compiler says when a Python string is handed to the C varargs
# logging methods. No call site does that any more (string values are
# formatted into the message before logging — see pyboy/logging/logging.pyx),
# so the patch is gone: the compiler's own diagnostic is the guard against
# reintroducing it, and it fires on any Cython version rather than depending
# on one exact message string.


class build_ext(_build_ext):
    def initialize_options(self):
        super().initialize_options()
        # This is only for Cythonize. See finalize_options.
        if sys.platform == "win32":
            thread_count = 0  # Disables multiprocessing
        else:
            thread_count = cpu_count()

        # Fixing issue with nthreads in Cython
        if ((3, 8) <= sys.version_info[:2] and sys.platform == "darwin") or (
            (3, 14) <= sys.version_info[:2] and sys.platform == "linux"
        ):
            multiprocessing.set_start_method("fork", force=True)

        cflags = ["-O3"]
        if not DEBUG:
            cflags.append("-DCYTHON_WITHOUT_ASSERTIONS")
        # NOTE: For performance. Check if other platforms need an equivalent change.
        if sys.platform == "darwin":
            cflags.append("-DCYTHON_INLINE=inline __attribute__ ((__unused__)) __attribute__((always_inline))")

        sources = list(prep_pxd_py_files())

        def extension(src):
            return Extension(
                src.split(".")[0].replace(os.sep, "."),
                [pregenerated_c(src) if USE_PREGENERATED_C else src],
                extra_compile_args=cflags,
                extra_link_args=[] if DEBUG else ["-s", "-w"],
                include_dirs=[np.get_include()],
            )

        extensions = [extension(src) for src in sources]
        if USE_PREGENERATED_C:
            print(f"Building {len(extensions)} extensions from pre-generated C sources")
            self.distribution.ext_modules = extensions
        else:
            self.distribution.ext_modules = cythonize(
                extensions,
                nthreads=thread_count,
                annotate=False,
                gdb_debug=False,
                language_level=LANGUAGE_LEVEL,
                compiler_directives=COMPILER_DIRECTIVES,
            )

    def finalize_options(self):
        # Use '-j' on the commandline to specify parallelism. Otherwise auto-detect.
        if getattr(self, "parallel", None) is None:
            self.parallel = cpu_count()
        super().finalize_options()

    def build_extension(self, ext):
        if IOS_BUILD_PLATFORM:
            apply_ios_flags(self, ext)
        super().build_extension(ext)


def pregenerated_c(src):
    """The C source generated for `src`, which must already exist."""
    path = os.path.splitext(src)[0] + ".c"
    if not os.path.isfile(path):
        raise SystemExit(
            f"PYBOY_USE_PREGENERATED_C is set but {path} does not exist. Generate the C for "
            f"every module first (language_level={LANGUAGE_LEVEL}, directives={COMPILER_DIRECTIVES}), "
            f"or unset the variable to run Cython as part of this build."
        )
    return path


def apply_ios_flags(command, ext):
    """Retarget one extension at the iOS SDK named by IOS_BUILD_PLATFORM.

    iOS has no runnable target interpreter and no importable build backend of
    its own, so the build runs on the host and is pointed at the target SDK by
    hand. Two things beyond the usual `-arch`/`-isysroot` pair matter:

    * Python's symbols are resolved when the embedding process loads the
      extension, not at link time — there is no libpython to link against —
      hence `-undefined dynamic_lookup`.
    * The extension has to come out a dynamic library rather than a loadable
      bundle. `-bundle` is what the host interpreter's LDSHARED carries, and it
      is what a build inherits by default, but Apple only accepts dynamic
      libraries inside an application bundle. Swapping the flag on the linker
      command is the whole change; nothing else about the target moves.

    `IOS_PYTHON_INCLUDE` optionally names the target Python framework's
    Headers/ directory, which is prepended so its headers win over the host's.
    """
    if IOS_BUILD_PLATFORM not in ("iphonesimulator", "iphoneos"):
        raise SystemExit(
            "IOS_BUILD_PLATFORM must be 'iphonesimulator' or 'iphoneos', got: " + repr(IOS_BUILD_PLATFORM)
        )

    sdk_path = subprocess.check_output(
        ["xcrun", "--sdk", IOS_BUILD_PLATFORM, "--show-sdk-path"], text=True
    ).strip()
    version_min = (
        f"-mios-simulator-version-min={IOS_MIN_VERSION}"
        if IOS_BUILD_PLATFORM == "iphonesimulator"
        else f"-miphoneos-version-min={IOS_MIN_VERSION}"
    )

    common = ["-arch", "arm64", "-isysroot", sdk_path, version_min]
    ext.extra_compile_args = list(ext.extra_compile_args or []) + common
    ext.extra_link_args = list(ext.extra_link_args or []) + common + [
        "-Wl,-undefined,dynamic_lookup",
        # Leave room in the Mach-O header for the install name to be rewritten
        # after the fact, which packaging an extension into a framework needs.
        "-Wl,-headerpad_max_install_names",
    ]

    python_include = os.getenv("IOS_PYTHON_INCLUDE")
    if python_include:
        ext.include_dirs = [python_include] + list(ext.include_dirs or [])

    # C++ extensions link through a separate linker; rewrite both so the swap
    # cannot silently miss one.
    for attr in ("linker_so", "linker_so_cxx"):
        linker = getattr(command.compiler, attr, None)
        if not linker:
            continue
        linker = ["-dynamiclib" if arg == "-bundle" else arg for arg in linker]
        if "-dynamiclib" not in linker:
            linker.append("-dynamiclib")
        setattr(command.compiler, attr, linker)


def prep_pxd_py_files():
    ignore_py_files = ["__main__.py", "manager_gen.py", "opcodes_gen.py", "conftest.py"]
    # Cython doesn't trigger a recompile on .py files, where only the .pxd file has changed. So we fix this here.
    # We also yield the py_files that have a .pxd file, as we feed these into the cythonize call.
    for root, dirs, files in os.walk(ROOT_DIR):
        for f in files:
            if os.path.splitext(f)[1] in [".py", ".pyx"] and f not in ignore_py_files:
                yield os.path.join(root, f)
            if os.path.splitext(f)[1] == ".pxd":
                py_file = os.path.join(root, os.path.splitext(f)[0]) + ".py"
                if os.path.isfile(py_file):
                    if os.path.getmtime(os.path.join(root, f)) > os.path.getmtime(py_file):
                        os.utime(py_file)


setup(
    cmdclass={
        "build_ext": build_ext,
    },
    ext_modules=[Extension("", [""])],  # Added to trigger a binary wheel
)
