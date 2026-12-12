#!/usr/bin/env python3
"""Generate src/capability/carried.rs: which `ffi` names mpi-native-sys carries, and what each needs.

Usage: python3 gen/gen_carried.py <src-dir>

Reads only checked-in sources under <src-dir> (`lib.rs`, every file it glob-re-exports with
`pub use <module>::*;`, and `generated_thunks.rs`), so no `mpi-rt-sys` is needed, and writes
`<src-dir>/capability/carried.rs`. A standalone run also needs `rustup` with a nightly
toolchain (the output goes through nightly `rustfmt`, see `classify_stubs.rustfmt`).
`gen/gen_stubs.py` calls `generate` at its end, so one generator run rewrites every generated
file together. Idempotent; the output is rustfmt-clean.

The file set is the `pub use <module>::*;` lines of `lib.rs`, so a new re-exported file cannot
be skipped. `stubs.rs` gives STUBS (every `crate::stub("NAME")`); every other file gives CARRIED:
`thunk!(NAME` and literal `resolve(<id>, "NAME")` are `Symbol("NAME")`; every `pub fn` must be
one of those too (`Symbol(self)`) or be listed in `RUST_ONLY`, `VIA` or `CONSTANT_FNS` of
`gen/classify_stubs.py`, otherwise this fails naming it; `constant!(A, B, ..)` (the aliases in
`constants.rs`) and the `[A, B -> T]` rows of `const_table!` in `consts.rs`
(`classify_stubs.table_accessors`) give `Constant` for both names; every top-level `pub const` /
`pub static` is `Rust`. Not covered: `pub type`,
`pub struct`, `pub enum`, and names reachable only through a `pub mod` path (`consts::`,
`loader::`, `detect::`), none of which is a root `ffi` name that needs a library decision.
"""
import pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import classify_stubs


def collapse(text):
    return re.sub(r"\s+", " ", text)


def strip_blocks(text):
    """Drop `macro_rules!` bodies and `#[cfg(test)]` modules (rustfmt puts their closing `}` in column 0)."""
    out, skipping = [], False
    for line in text.split("\n"):
        if not skipping and (line.startswith("macro_rules!") or line.startswith("#[cfg(test)]")):
            skipping = True
        if not skipping:
            out.append(line)
        elif line == "}":
            skipping = False
    return "\n".join(out)


def die(msg):
    sys.exit(f"gen_carried.py: {msg}")


def reexported(src):
    """The modules `lib.rs` glob-re-exports at the crate root, in order."""
    return re.findall(r"^pub use (\w+)::\*;", (src / "lib.rs").read_text(), re.M)


def collect(src):
    modules = reexported(src)
    if "stubs" not in modules:
        die("lib.rs does not `pub use stubs::*;`")
    sources = {m: strip_blocks((src / f"{m}.rs").read_text()) for m in modules if m != "stubs"}
    sources["generated_thunks"] = (src / "generated_thunks.rs").read_text()  # `include!`d by functions.rs
    stubs = (src / "stubs.rs").read_text()

    symbols = set()
    for text in sources.values():
        symbols |= set(re.findall(r"thunk!\( ?(\w+)", collapse(text)))
        symbols |= set(re.findall(r'resolve\( ?\w+, "(\w+)"', collapse(text)))

    carried = {n: ("Symbol", n) for n in symbols}
    pubfn = re.compile(r"pub (?:const )?(?:unsafe )?fn (\w+)")
    hand = set()
    for text in sources.values():
        hand |= set(pubfn.findall(collapse(text)))
    for name in sorted(hand - symbols):
        if name in classify_stubs.RUST_ONLY:
            carried[name] = ("Rust", None)
        elif name in classify_stubs.VIA:
            via = classify_stubs.VIA[name]
            if via not in symbols:
                die(f"{name} is listed in VIA as {via}, which is not a thunk!/resolve name")
            carried[name] = ("Symbol", via)
        elif name in classify_stubs.CONSTANT_FNS:
            carried[name] = ("Constant", None)
        else:
            die(f"hand-written `pub fn {name}` is not classified: it is neither a thunk!/resolve name "
                "nor in RUST_ONLY, VIA or CONSTANT_FNS of gen/classify_stubs.py")
    for table in (classify_stubs.RUST_ONLY, classify_stubs.VIA, classify_stubs.CONSTANT_FNS):
        for name in table:
            if name not in hand:
                die(f"{name} is classified in classify_stubs.py but not a hand-written `pub fn`")

    # Top-level items only (rustfmt puts them in column 0), so an associated `pub const` of an
    # `impl` is not taken for a root name.
    pubconst = re.compile(r"^pub (?:const|static) (?:mut )?(\w+):", re.M)
    for text in sources.values():
        for n in pubconst.findall(text):
            if n in carried:
                die(f"{n} is carried twice")
            carried[n] = ("Rust", None)
        for a, b in re.findall(r"constant!\( ?(\w+), (\w+),", collapse(text)):
            for n in (a, b):
                if n in carried:
                    die(f"{n} is carried twice")
                carried[n] = ("Constant", None)

    for a, b in classify_stubs.table_accessors(src):
        for n in (a, b):
            if n in carried:
                die(f"{n} is carried twice")
            carried[n] = ("Constant", None)

    stub_names = re.findall(r'crate::stub\("(\w+)"\)', stubs)
    if len(stub_names) != len(set(stub_names)):
        die("a name is stubbed twice")
    both = set(stub_names) & set(carried)
    if both:
        die(f"names both carried and stubbed: {sorted(both)}")
    return carried, sorted(stub_names)


def render(carried, stubs):
    lines = [
        "//! The generated carried list; see the parent module.",
        "//!",
        "//! Generated by `gen/gen_carried.py` from the files `lib.rs` glob-re-exports and",
        "//! `generated_thunks.rs`; do not edit.",
        "",
        "use super::Backing;",
        "",
        "/// Every carried `ffi` name, sorted, with what it needs at run time.",
        "pub static CARRIED: &[(&str, Backing)] = &[",
    ]
    for name in sorted(carried):
        kind, arg = carried[name]
        backing = f'Backing::Symbol("{arg}")' if kind == "Symbol" else f"Backing::{kind}"
        lines.append(f'    ("{name}", {backing}),')
    lines += ["];", "", "/// Every `ffi` name that is a panic stub, sorted.", "pub static STUBS: &[&str] = &["]
    lines += [f'    "{n}",' for n in stubs]
    lines += ["];", ""]
    return classify_stubs.rustfmt("\n".join(lines))


def generate(src):
    src = pathlib.Path(src)
    carried, stubs = collect(src)
    (src / "capability").mkdir(exist_ok=True)
    (src / "capability" / "carried.rs").write_text(render(carried, stubs))
    print(f"{len(carried)} carried, {len(stubs)} stubs", file=sys.stderr)
    if src.resolve() != (pathlib.Path(__file__).resolve().parent.parent / "src"):
        print(f"gen_carried.py: wrote {src / 'capability' / 'carried.rs'}; the checked-in "
              "mpi-native-sys/src/capability/carried.rs was NOT updated", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    generate(sys.argv[1])
