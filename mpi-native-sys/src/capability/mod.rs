//! B: which `ffi` names this crate carries, and what each needs at run time. Generated data
//! (`carried.rs`). A, [`availability`], combines it with the refusal list and the library
//! loaded in this process.
//!
//! `CARRIED` covers the root `ffi` names of these kinds, taken from every file `lib.rs`
//! glob-re-exports (`pub use <module>::*;`) except `stubs.rs`: functions (`pub fn`, `thunk!`,
//! literal `resolve`), `RSMPI_*` accessors (`constant!` and the hand-written ones), and
//! top-level `pub const` / `pub static` items (`Backing::Rust`). `STUBS` is the `crate::stub`
//! names of `stubs.rs`. Not covered: `pub type`, `pub struct`, `pub enum`, and names that exist
//! only behind a `pub mod` path (`consts::`, `loader::`, `detect::`), which are not root `ffi`
//! names.
//!
//! Under the `mpi-native-sys-backend` feature of `rsmpi-rt`, `mpi::ffi` is
//! `pub use mpi_native_sys::*;`, so this module is reachable there as `mpi::ffi::capability`
//! (and not under the default `mpi-sys` backend, whose `ffi` has no such module).

use crate::{detect::LoadError, UnsupportedReason};

/// What a carried name needs at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backing {
    /// A function looked up in the loaded library by this C name (`dlsym`).
    Symbol(&'static str),
    /// Computed in Rust; needs no library (`MPI_Aint_add`, `RSMPI_SUCCESS`, ...).
    Rust,
    /// An `RSMPI_*` accessor that returns a value of the loaded family's table. A data symbol
    /// that table needs and the library lacks already fails the load (`LoadError`).
    Constant,
}

mod carried;
pub use carried::{CARRIED, STUBS};

/// Whether a name can be called on the library in this process (the answer of [`availability`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Availability {
    /// A call can reach the library (or Rust code that needs none).
    Available,
    /// A call raises `UnsupportedMpiCall` with this reason.
    Unsupported(UnsupportedReason),
    /// Not a name of this crate's `ffi` (neither carried nor stubbed).
    UnknownName,
}

/// A: whether `name` can be called on the library in this process. `name` is the full C name
/// (`MPI_Allreduce`, `RSMPI_COMM_WORLD`, `MPIX_...`); the payload of a raised
/// `UnsupportedMpiCall` keeps the short name.
///
/// It answers in this order:
///
/// 1. a name in [`STUBS`] is `Unsupported(Stub)`, without a library;
/// 2. a name that is not a key of [`CARRIED`] is `UnknownName`, without a library;
/// 3. a [`Backing::Rust`] name (`MPI_Aint_add`, `RSMPI_SUCCESS`, the `pub const` values such as
///    `STATUS_BYTES`) is `Available`, without a library: no call of it reaches one;
/// 4. otherwise it needs the library: it attaches to the one already in the process
///    ([`loader::library`](crate::loader::library)) and returns that function's error when there
///    is none. **It never loads a library**, so asking cannot change what the process runs on;
/// 5. a name refused on that library (`MPI_Abort` while a host owns MPI) is `Unsupported(Refused)`;
/// 6. a [`Backing::Constant`] name is `Available`. A data symbol the constants need and the
///    library lacks fails the load, so once a library is attached a constant is `Available`;
/// 7. a [`Backing::Symbol`] name is `Available` when the library exports it and
///    `Unsupported(NotExported)` when not: the lookup a call would do.
///
/// It never raises and does not touch `stub_hits`.
pub fn availability(name: &str) -> Result<Availability, LoadError> {
    if STUBS.contains(&name) {
        return Ok(Availability::Unsupported(UnsupportedReason::Stub));
    }
    let Some((_, backing)) = CARRIED.iter().find(|(n, _)| *n == name) else {
        return Ok(Availability::UnknownName);
    };
    if matches!(backing, Backing::Rust) {
        return Ok(Availability::Available);
    }
    let lib = crate::loader::library()?;
    if crate::refused(lib, name) {
        return Ok(Availability::Unsupported(UnsupportedReason::Refused));
    }
    Ok(match backing {
        Backing::Rust | Backing::Constant => Availability::Available, // Rust returned above
        Backing::Symbol(symbol) => match crate::functions::exported(lib, symbol) {
            Some(_) => Availability::Available,
            None => Availability::Unsupported(UnsupportedReason::NotExported),
        },
    })
}

#[cfg(test)]
mod tests {
    //! Drift test: `CARRIED` and `STUBS` match the sources they are generated from, entry by
    //! entry, backing included. It reads the sources and builds its expectation here, from the
    //! sources and not from `carried.rs`, and it says nothing about any MPI library. The file
    //! set is the `pub use <module>::*;` lines of `lib.rs` (so a new re-exported file is read,
    //! not skipped), and the expected backing of every name comes from the source, not from the
    //! generator's tables (`RUST_ONLY`, `VIA`, `CONSTANT_FNS` in `gen/classify_stubs.py`):
    //! a `thunk!`/literal `resolve` name is `Symbol(itself)`; `constant!` names (the aliases in
    //! `constants.rs`), the accessors of the rows of `const_table!` in `consts.rs` (read from the
    //! compiler-expanded `CONST_ROWS`, not parsed from the text a second time) and hand-written
    //! functions whose body reads `loaded_for(` are `Constant`; top-level `pub const` / `pub static`
    //! items and hand-written functions that call no carried name are `Rust`; a hand-written
    //! function that calls exactly one carried name takes that name's backing (`RSMPI_Wtime`
    //! is `Symbol("MPI_Wtime")`, `RSMPI_IN_PLACE_fn` is `Constant`). The parsing is still the
    //! generator's rules implemented a second time (line-based stripping of `macro_rules!` and
    //! `#[cfg(test)]` blocks, literal-only `resolve`), so a rule both get wrong (a `pub fn`
    //! inside a `macro_rules!` body, a `resolve` with a non-literal name outside a hand-written
    //! function body) is not caught.

    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    /// Answers that need no library. They prove the comparisons only: that a name is looked up in
    /// the lists. Nothing here says a library answers right (the scenario tests do, on the legs).
    #[test]
    fn availability_without_a_library() {
        for stub in ["MPI_Comm_spawn_multiple", "MPIX_Query_cuda_support"] {
            assert_eq!(
                availability(stub).ok(),
                Some(Availability::Unsupported(UnsupportedReason::Stub)),
                "{stub}"
            );
        }
        assert_eq!(
            availability("MPI_Foo").ok(),
            Some(Availability::UnknownName)
        );
    }

    /// Every `Backing::Rust` name (functions, accessors and the `pub const` values such as
    /// `STATUS_BYTES` and `RSMPI_MAX_INFO_KEY`) is `Available` with no library attached: the whole
    /// backing class from the generated list, not a sample. The unit-test binary attaches none.
    #[test]
    fn rust_backed_names_are_available_without_a_library() {
        let rust: Vec<_> = CARRIED
            .iter()
            .filter(|(_, b)| matches!(b, Backing::Rust))
            .map(|(n, _)| *n)
            .collect();
        for name in ["MPI_Aint_add", "STATUS_BYTES", "RSMPI_MAX_INFO_KEY"] {
            assert!(rust.contains(&name), "{name} is Backing::Rust");
        }
        for name in rust {
            assert_eq!(
                availability(name).ok(),
                Some(Availability::Available),
                "{name}"
            );
        }
    }

    fn collapse(s: &str) -> String {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Drops `macro_rules!` bodies and `#[cfg(test)]` modules (closing `}` in column 0).
    fn strip_blocks(text: &str) -> String {
        let mut out = Vec::new();
        let mut skipping = false;
        for line in text.lines() {
            if !skipping && (line.starts_with("macro_rules!") || line.starts_with("#[cfg(test)]")) {
                skipping = true;
            }
            if !skipping {
                out.push(line);
            } else if line == "}" {
                skipping = false;
            }
        }
        out.join("\n")
    }

    /// Drops whole-line comments, so a doc sentence cannot look like code.
    fn strip_comments(text: &str) -> String {
        text.lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn ident(s: &str) -> &str {
        let end = s
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(s.len());
        &s[..end]
    }

    /// The text after every occurrence of `prefix` in `text`, without leading spaces (so
    /// `thunk!(X` and `thunk!( X` read the same after whitespace collapsing).
    fn rests<'a>(text: &'a str, prefix: &'a str) -> impl Iterator<Item = &'a str> {
        text.match_indices(prefix)
            .map(move |(i, _)| text[i + prefix.len()..].trim_start())
    }

    /// The identifier after every occurrence of `prefix` in `text`.
    fn after<'a>(text: &'a str, prefix: &'a str) -> Vec<&'a str> {
        rests(text, prefix)
            .map(ident)
            .filter(|s| !s.is_empty())
            .collect()
    }

    fn set(names: Vec<&str>) -> BTreeSet<String> {
        names.into_iter().map(String::from).collect()
    }

    fn read(file: &str) -> String {
        let path = format!("{}/src/{file}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
    }

    /// The modules `lib.rs` glob-re-exports at the crate root.
    fn reexported_modules() -> Vec<String> {
        read("lib.rs")
            .lines()
            .filter_map(|l| l.strip_prefix("pub use ")?.strip_suffix("::*;"))
            .map(String::from)
            .collect()
    }

    /// Identifiers directly followed by `(` in `body`.
    fn callees(body: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let (mut start, mut in_ident) = (0, false);
        for (i, c) in body.char_indices().chain([(body.len(), ' ')]) {
            let id_char = c.is_ascii_alphanumeric() || c == '_';
            if id_char && !in_ident {
                start = i;
            }
            if !id_char && in_ident && c == '(' {
                out.insert(body[start..i].to_string());
            }
            in_ident = id_char;
        }
        out
    }

    /// What a hand-written `pub fn` needs, from its own body. `known` is every other carried name.
    fn body_backing(
        name: &str,
        bodies: &BTreeMap<String, String>,
        known: &BTreeMap<String, Backing>,
        hand: &BTreeSet<String>,
        depth: usize,
    ) -> Backing {
        let body = &bodies[name];
        assert!(
            !body.contains("resolve(") && !body.contains("thunk!"),
            "{name} is hand-written but looks a symbol up with a non-literal name: \
             the list cannot say which"
        );
        assert!(depth < 4, "{name}: delegation chain too deep");
        if body.contains("loaded_for(") {
            return Backing::Constant;
        }
        let calls: Vec<String> = callees(body)
            .into_iter()
            .filter(|c| c != name && (known.contains_key(c) || hand.contains(c)))
            .collect();
        match calls.as_slice() {
            [] => Backing::Rust,
            [one] if hand.contains(one) => body_backing(one, bodies, known, hand, depth + 1),
            [one] => known[one],
            many => panic!("{name} calls several carried names ({many:?}): classify it by hand"),
        }
    }

    fn put(expected: &mut BTreeMap<String, Backing>, name: &str, backing: Backing) {
        assert!(
            expected.insert(name.to_string(), backing).is_none(),
            "{name} is defined twice in the sources"
        );
    }

    #[test]
    fn carried_list_matches_the_sources() {
        let modules = reexported_modules();
        assert!(
            modules.iter().any(|m| m == "stubs"),
            "lib.rs no longer re-exports stubs"
        );
        // Every re-exported file but `stubs.rs`, plus the `include!`d `generated_thunks.rs`.
        let mut texts = BTreeMap::new();
        for m in modules.iter().filter(|m| *m != "stubs") {
            texts.insert(m.clone(), strip_blocks(&read(&format!("{m}.rs"))));
        }
        texts.insert("generated_thunks".into(), read("generated_thunks.rs"));
        let stubs = collapse(&read("stubs.rs"));

        let mut expected: BTreeMap<String, Backing> = BTreeMap::new();
        // Names looked up in the library: `thunk!` and literal `resolve` calls.
        let mut symbols = BTreeSet::new();
        for text in texts.values() {
            let text = collapse(text);
            symbols.extend(set(after(&text, "thunk!(")));
            for rest in rests(&text, "resolve(") {
                if let Some(q) = rest
                    .strip_prefix(ident(rest))
                    .and_then(|r| r.strip_prefix(", \""))
                {
                    symbols.insert(ident(q).to_string());
                }
            }
        }
        for s in &symbols {
            put(
                &mut expected,
                s,
                Backing::Symbol(Box::leak(s.clone().into_boxed_str())),
            );
        }
        // `constant!` aliases and top-level `pub const` / `pub static` items.
        let mut hand = BTreeSet::new();
        let mut bodies = BTreeMap::new();
        for text in texts.values() {
            for line in text.lines() {
                for kw in ["pub const ", "pub static mut ", "pub static "] {
                    if let Some(rest) = line.strip_prefix(kw) {
                        let n = ident(rest);
                        if n != "fn" && n != "unsafe" && rest[n.len()..].starts_with(':') {
                            put(&mut expected, n, Backing::Rust);
                        }
                    }
                }
            }
            let flat = collapse(text);
            for rest in rests(&flat, "constant!(") {
                let first = ident(rest);
                let second = ident(rest[first.len()..].strip_prefix(", ").unwrap_or(""));
                assert!(
                    !first.is_empty() && !second.is_empty(),
                    "cannot read the names of a `constant!(` call: {}",
                    &rest[..rest.len().min(60)]
                );
                put(&mut expected, first, Backing::Constant);
                put(&mut expected, second, Backing::Constant);
            }
            // Hand-written functions: the name and the text up to the next item.
            let code = collapse(&strip_comments(text));
            for kw in [
                "pub fn ",
                "pub unsafe fn ",
                "pub const fn ",
                "pub const unsafe fn ",
            ] {
                for (i, _) in code.match_indices(kw) {
                    let after_kw = &code[i + kw.len()..];
                    let n = ident(after_kw);
                    let end = after_kw.find(" pub ").unwrap_or(after_kw.len());
                    if !symbols.contains(n) {
                        hand.insert(n.to_string());
                        bodies.insert(n.to_string(), after_kw[n.len()..end].to_string());
                    }
                }
            }
        }
        // The accessors of the table's rows, from the macro's own expansion.
        for (_, accessors, _) in crate::consts::CONST_ROWS {
            for name in *accessors {
                put(&mut expected, name, Backing::Constant);
            }
        }
        let known = expected.clone();
        for n in &hand {
            let backing = body_backing(n, &bodies, &known, &hand, 0);
            put(&mut expected, n, backing);
        }
        let expected_stubs = set(after(&stubs, "crate::stub(\""));

        let carried_names: Vec<&str> = CARRIED.iter().map(|(n, _)| *n).collect();
        let carried_set = set(carried_names.clone());
        assert_eq!(
            carried_names.len(),
            carried_set.len(),
            "CARRIED has a duplicate"
        );
        assert_eq!(
            STUBS.len(),
            set(STUBS.to_vec()).len(),
            "STUBS has a duplicate"
        );
        let diff = |a: &BTreeSet<String>, b: &BTreeSet<String>| {
            a.difference(b).cloned().collect::<Vec<_>>()
        };
        let expected_set: BTreeSet<String> = expected.keys().cloned().collect();
        let stubs_set = set(STUBS.to_vec());
        assert!(
            expected_set == carried_set,
            "the sources and CARRIED disagree (rerun gen/gen_stubs.py, see docs/codegen.md): \
             in the sources only: {:?}; in CARRIED only: {:?}",
            diff(&expected_set, &carried_set),
            diff(&carried_set, &expected_set)
        );
        assert!(
            expected_stubs == stubs_set,
            "the sources and STUBS disagree (rerun gen/gen_stubs.py, see docs/codegen.md): \
             in the sources only: {:?}; in STUBS only: {:?}",
            diff(&expected_stubs, &stubs_set),
            diff(&stubs_set, &expected_stubs)
        );
        assert!(
            carried_set.is_disjoint(&expected_stubs),
            "a name is both carried and stubbed"
        );
        for (name, backing) in CARRIED {
            assert_eq!(
                Some(backing),
                expected.get(*name),
                "{name}: CARRIED says {backing:?}, the sources say {:?} \
                 (rerun gen/gen_stubs.py, see docs/codegen.md)",
                expected[*name]
            );
        }
    }

    /// The names in the first column of the main table of `gen/coverage.md`, with its last
    /// column (`generated` or `stub`).
    fn coverage_rows() -> Vec<(String, String)> {
        let path = format!("{}/gen/coverage.md", env!("CARGO_MANIFEST_DIR"));
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        text.lines()
            .filter_map(|l| {
                let cells: Vec<&str> = l
                    .trim()
                    .trim_matches('|')
                    .split('|')
                    .map(str::trim)
                    .collect();
                let last = *cells.last()?;
                (l.starts_with('|') && cells.len() == 5 && matches!(last, "generated" | "stub"))
                    .then(|| (cells[0].to_string(), last.to_string()))
            })
            .collect()
    }

    /// `gen/coverage.md` lists exactly the names that are not carried: its `stub` rows are
    /// `STUBS`, its `generated` rows are the `thunk!` names of `generated_thunks.rs`, and no
    /// accessor of the table (or alias) is in it. `gen/gen_stubs.py` writes the file, but no CI
    /// job runs it (it needs `mpi-rt-sys`), so this is the check that the file cannot diverge.
    #[test]
    fn coverage_md_matches_the_stubs_and_the_table() {
        let rows = coverage_rows();
        // Fail closed: a changed layout of the file must not make the test vacuous.
        assert!(
            !rows.is_empty(),
            "no row of the main table of gen/coverage.md was parsed"
        );
        let diff = |a: &BTreeSet<String>, b: &BTreeSet<String>| {
            a.difference(b).cloned().collect::<Vec<_>>()
        };
        let with = |kind: &str| -> BTreeSet<String> {
            rows.iter()
                .filter(|(_, k)| k == kind)
                .map(|(n, _)| n.clone())
                .collect()
        };
        let (md_stubs, md_generated) = (with("stub"), with("generated"));
        let stubs = set(STUBS.to_vec());
        assert!(
            md_stubs == stubs,
            "the `stub` rows of coverage.md and STUBS disagree (rerun gen/gen_stubs.py, see \
             docs/codegen.md): in coverage.md only: {:?}; in STUBS only: {:?}",
            diff(&md_stubs, &stubs),
            diff(&stubs, &md_stubs)
        );
        let thunks = collapse(&read("generated_thunks.rs"));
        let generated = set(after(&thunks, "thunk!("));
        assert!(
            md_generated == generated,
            "the `generated` rows of coverage.md and generated_thunks.rs disagree (rerun \
             gen/gen_stubs.py, see docs/codegen.md): in coverage.md only: {:?}; in \
             generated_thunks.rs only: {:?}",
            diff(&md_generated, &generated),
            diff(&generated, &md_generated)
        );

        let listed: BTreeSet<String> = rows.iter().map(|(n, _)| n.clone()).collect();
        let mut carried_constants: BTreeSet<String> = crate::consts::CONST_ROWS
            .iter()
            .flat_map(|(_, accessors, _)| accessors.iter().map(|a| a.to_string()))
            .collect();
        let constants = collapse(&strip_blocks(&read("constants.rs")));
        for rest in rests(&constants, "constant!(") {
            let first = ident(rest);
            let second = ident(rest[first.len()..].strip_prefix(", ").unwrap_or(""));
            carried_constants.extend([first.to_string(), second.to_string()]);
        }
        assert!(
            carried_constants.len() > 2,
            "no carried constant was read from the table"
        );
        let both: Vec<_> = listed.intersection(&carried_constants).collect();
        assert!(
            both.is_empty(),
            "carried constants are listed in coverage.md (rerun gen/gen_stubs.py, see \
             docs/codegen.md): {both:?}"
        );
    }

    /// Every row names its sources for all three families, in the format
    /// `MPICH: <text>; Open MPI: <text>; standard ABI: <text>`.
    #[test]
    fn every_const_row_cites_all_three_families() {
        assert!(!crate::consts::CONST_ROWS.is_empty(), "no rows");
        for (field, _, cite) in crate::consts::CONST_ROWS {
            let ok = (|| {
                let after_mpich = cite.strip_prefix("MPICH: ")?;
                let (mpich, rest) = after_mpich.split_once("; Open MPI: ")?;
                let (ompi, abi) = rest.split_once("; standard ABI: ")?;
                Some([mpich, ompi, abi].iter().all(|t| !t.trim().is_empty()))
            })();
            assert_eq!(
                ok,
                Some(true),
                "the cite of `{field}` does not name MPICH, Open MPI and the standard ABI, each \
                 with a source, in that order: {cite:?}"
            );
        }
    }
}
