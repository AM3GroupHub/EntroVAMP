"""The environment recipe is a committed artifact and must stay runnable in shape.

Nothing here builds PLUMED -- that takes twenty minutes and a compiler. These pin what a
reader gets from the repository: a recipe that parses, that carries the things the
source build cannot do without (the metatomic module flag, the GIL patch applied before
configure, a library path that is assigned rather than inherited, and a scrub of any
other conda env's compiler activation), and that does not hardcode this cluster.

Each trap test is written against the mutation that would reintroduce it, not against
the presence of a word: the first build of this recipe failed on an inherited
`CC="${CC:-...}"` fallback that a word-grep would have passed.
"""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
SETUP = REPO / "env" / "setup_env.sh"
BUILD = REPO / "env" / "build_plumed.sh"
PATCH = REPO / "env" / "plumed_metatomic_gil.patch"


def _code(path: Path) -> str:
    """The script with comment lines dropped, so a commented-out command does not count."""
    return "\n".join(line for line in path.read_text().splitlines()
                     if not line.lstrip().startswith("#"))


def _line_index(text: str, pattern: str) -> int:
    """Line number of the first line matching an anchored regex, or fail saying which."""
    for i, line in enumerate(text.splitlines()):
        if re.match(pattern, line):
            return i
    raise AssertionError(f"no line matches {pattern!r}")


def test_the_recipe_scripts_parse():
    for script in (SETUP, BUILD):
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_plumed_is_configured_with_the_metatomic_module_and_its_libraries():
    configure = re.search(r"^\./configure (?:[^\n]*\\\n)*[^\n]*$", _code(BUILD), re.M)
    assert configure, "no ./configure invocation"
    flags = configure.group(0).replace("\\\n", " ").split()
    for flag in ("--enable-modules=+metatomic", "--enable-libtorch", "--enable-libmetatomic"):
        assert flag in flags, f"./configure lacks {flag}"


def test_the_gil_patch_is_committed_and_touches_metatomic_cpp():
    assert PATCH.is_file()
    assert re.search(r"^--- a/src/metatomic/metatomic\.cpp$", PATCH.read_text(), re.M)
    assert re.search(r"^\+\+\+ b/src/metatomic/metatomic\.cpp$", PATCH.read_text(), re.M)


def test_the_gil_patch_is_applied_from_the_committed_file_before_configure():
    # Anchored: a commented-out line, `patch -p1 < /dev/null  # ...gil.patch`, or the
    # patch moved after configure/make all fail here.
    code = BUILD.read_text()
    assert re.search(r'^HERE="\$\(cd "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)" && pwd\)"$',
                     code, re.M), "HERE must be the directory holding build_plumed.sh"
    patch_at = _line_index(code, r'^patch -p1 < "\$HERE/plumed_metatomic_gil\.patch"\s*$')
    assert patch_at < _line_index(code, r"^\./configure "), "patch must precede configure"
    assert patch_at < _line_index(code, r"^make\b"), "patch must precede make"


def test_both_library_paths_are_assigned_never_appended():
    # The login node's HPC modules put an NVHPC libgomp.so.1 first on LD_LIBRARY_PATH and
    # the plumed CLI's link rule ignores LDFLAGS, so `ld` falls back to LIBRARY_PATH --
    # the half that actually fixes the link. Both must be ASSIGNED, and no assignment
    # anywhere in the script may read the variable's previous value.
    code = _code(BUILD)
    for var in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        assigns = re.findall(rf"(?:^|[\s;])(?:export\s+)?{var}=(.*)$", code, re.M)
        assert assigns, f"{var} is never assigned"
        assert re.search(rf"^export {var}=", code, re.M), f"{var} must be exported"
        for rhs in assigns:
            assert not re.search(rf"\$\{{?{var}\b", rhs), f"{var} is appended: {var}={rhs}"


def test_the_callers_compiler_activation_is_scrubbed_before_use():
    # Measured: with another conda env activated, its CC/CXX/CFLAGS/LDFLAGS reached
    # configure and the installed plumed got an RPATH into that env.
    code = _code(BUILD)
    loop = re.search(r"^for v in ((?:[^\n]*\\\n)*[^\n]*); do\n\s*unset \"\$v\"\n\s*done$",
                     code, re.M)
    assert loop, 'no `for v in ...; do unset "$v"; done` loop'
    names = set(loop.group(1).replace("\\\n", " ").split())
    required = {"CC", "CXX", "FC", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
                "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"}
    assert required <= names, f"not unset: {sorted(required - names)}"
    scrub_at = loop.start()
    for var in ("CC", "CXX", "FC"):
        m = re.search(rf'^export {var}="\$P/bin/x86_64-conda-linux-gnu-[a-z+]+"$', code, re.M)
        assert m, f"{var} must be set to the prefix's own compiler, with no fallback"
        assert m.start() > scrub_at, f"{var} is set before the scrub"
        assert f"${{{var}:-" not in code, f"{var} must not fall back to the caller's value"
    for var in ("CPPFLAGS", "LDFLAGS"):
        m = re.search(rf"^export {var}=", code, re.M)
        assert m and m.start() > scrub_at, f"{var} must be rebuilt after the scrub"


def test_the_installed_plumed_is_checked_without_a_library_path():
    # A broken RPATH hides behind the script's own LD_LIBRARY_PATH; the check that gates
    # the build must run the installed binary the way a user will.
    code = _code(BUILD)
    calls = [line for line in code.splitlines() if re.search(r'plumed"? config show', line)]
    assert calls, "the build never runs `plumed config show`"
    for line in calls:
        assert re.search(r"\benv -u LD_LIBRARY_PATH -u LIBRARY_PATH \"\$P/bin/plumed\" config show",
                         line), f"not run under env -u: {line.strip()}"


def test_the_tarball_download_fails_loudly_and_is_checksummed():
    code = _code(BUILD)
    assert re.search(r"^\s*curl -fL ", code, re.M), "curl without -f saves an HTTP error page"
    assert re.search(r'^PLUMED_SHA256="\$\{PLUMED_SHA256:-[0-9a-f]{64}\}"$', code, re.M)
    sha_at = _line_index(code, r'^echo "\$PLUMED_SHA256  \$TARBALL" \| sha256sum -c -')
    assert sha_at < _line_index(code, r"^rm -rf .* && tar xzf "), "checksum before extracting"


def test_a_relative_prefix_is_refused_before_anything_runs():
    code = _code(BUILD)
    case_at = _line_index(code, r'^case "\$P" in$')
    assert re.search(r'^case "\$P" in\n\s*/\*\) ;;\n\s*\*\) .*exit 1;;\nesac$', code, re.M)
    assert case_at < _line_index(code, r'^"\$PY" -c "import torch'), "check before first use"


def test_setup_pins_the_stack_the_plumed_build_was_verified_with():
    code = _code(SETUP)
    assert 'TORCH_PIN="${ENTROVAMP_TORCH_PIN:-torch==2.6.0+cu124}"' in code
    assert "metatomic-torch==0.1.17" in code
    assert 'PIP_CONSTRAINT="$ENV_PREFIX/entrovamp-constraints.txt"' in code
    assert re.search(r'^if \[ "\$\{ENTROVAMP_SKIP_PLUMED:-0\}" != "1" \]; then$', code, re.M), \
        "PLUMED must be built unless explicitly skipped"


def test_no_cluster_paths_in_the_recipe():
    for path in (SETUP, BUILD, PATCH):
        text = path.read_text()
        assert "/scratch/users/" not in text, path.name
        assert "/home/users/" not in text, path.name
