#!/usr/bin/env python3
"""Classify every panic stub in src/stubs.rs into a coverage bucket.

Library of gen/gen_stubs.py, which writes coverage.md; running this file prints the same text.

The surface is every `ffi` name that the hand-written carried set (src/functions.rs,
src/constants.rs) does not define; `gen/gen_stubs.py` imports `load_surface`/`classify` from
here and emits the `mechanical` bucket as `thunk!` lines. The last column of coverage.md says
whether a name is generated or still a panic stub.

Buckets (hardest wins): callback > handle-array > width > status-out > handle-out >
mechanical. `constant` (RSMPI_* accessors) and `refuse-candidate` (maintainer decision,
candidate only) are decided first. A separate column flags pointer arguments that can carry a
per-family sentinel (MPI_IN_PLACE, MPI_BOTTOM, ...), which must not be passed through
unchanged.
"""
import pathlib, re, sys

here = pathlib.Path(__file__).resolve().parent.parent / "src"

HANDLES = {"MPI_Comm", "MPI_Datatype", "MPI_Errhandler", "MPI_File", "MPI_Group", "MPI_Info",
           "MPI_Message", "MPI_Op", "MPI_Request", "MPI_Win"}
WIDTH = {"MPI_Aint", "MPI_Count", "MPI_Offset", "MPI_Fint"}

# Candidates only; the maintainer decides.
REFUSE = {
    "MPI_Abort": "terminates the whole job; host-owned MPI",
    "MPI_Init": "host owns MPI; MPI_Init_thread is carried",
    "MPI_Pcontrol": "variadic profiling hook; cannot be forwarded through a fixed thunk",
    "MPI_Attr_get": "removed MPI-1 name",
    "MPI_Attr_put": "removed MPI-1 name",
    "MPI_Attr_delete": "removed MPI-1 name",
    "MPI_Keyval_create": "removed MPI-1 name",
    "MPI_Keyval_free": "removed MPI-1 name",
    "MPI_Errhandler_create": "removed MPI-1 name",
    "MPI_Errhandler_set": "removed MPI-1 name",
    "MPI_Errhandler_get": "removed MPI-1 name",
    "MPI_Address": "removed MPI-1 name",
    "MPI_Type_extent": "removed MPI-1 name",
    "MPI_Type_lb": "removed MPI-1 name",
    "MPI_Type_ub": "removed MPI-1 name",
    "MPI_Type_hvector": "removed MPI-1 name",
    "MPI_Type_hindexed": "removed MPI-1 name",
    "MPI_Type_struct": "removed MPI-1 name",
    "MPI_Handler_function": "removed MPI-1 name",
    **{n: "removed MPI-1 name (deleted in MPI-3.0)" for n in (
        "RSMPI_DUP_FN", "RSMPI_DUP_FN_fn", "RSMPI_NULL_COPY_FN", "RSMPI_NULL_COPY_FN_fn",
        "RSMPI_NULL_DELETE_FN", "RSMPI_NULL_DELETE_FN_fn", "RSMPI_COMBINER_HINDEXED",
        "RSMPI_COMBINER_HINDEXED_fn", "RSMPI_COMBINER_HVECTOR", "RSMPI_COMBINER_HVECTOR_fn",
        "RSMPI_COMBINER_STRUCT", "RSMPI_COMBINER_STRUCT_fn")},
}

# Otherwise-mechanical functions whose int arguments/outputs can hold per-family constant values.
OUTPUT_SENTINELS = {
    "MPI_Cart_shift": "outputs may be MPI_PROC_NULL, whose value differs per family",
    "MPI_Group_translate_ranks": "outputs may be MPI_UNDEFINED/MPI_PROC_NULL, per-family values",
    "MPI_Group_compare": "result is an MPI_IDENT/MPI_SIMILAR/... enum with per-family values",
    "MPI_Topo_test": "result is an MPI_CART/MPI_GRAPH/... enum with per-family values",
    "MPI_Type_get_envelope": "combiner output is an MPI_COMBINER_* enum with per-family values",
    "MPI_Error_class": "error class output is an MPI_ERR_* value, per-family numbering",
    "MPI_Win_lock": "lock_type and assert are per-family constants (MPI_LOCK_*, MPI_MODE_*)",
    "MPI_Win_lock_all": "assert is a per-family MPI_MODE_* constant",
    "MPI_Win_fence": "assert is a per-family MPI_MODE_* constant",
    "MPI_Win_post": "assert is a per-family MPI_MODE_* constant",
    "MPI_Win_start": "assert is a per-family MPI_MODE_* constant",
    "MPI_File_get_amode": "amode output is a per-family MPI_MODE_* bit set",
    "MPI_Comm_call_errhandler": "errorcode is a per-family MPI_ERR_* value",
    "MPI_File_call_errhandler": "errorcode is a per-family MPI_ERR_* value",
    "MPI_Win_call_errhandler": "errorcode is a per-family MPI_ERR_* value",
    "MPI_Add_error_string": "errorcode is a per-family MPI_ERR_* value",
}

# Sentinel-carrying pointer arguments, by parameter name.
SENTINEL_NAMES = {
    "sendbuf": "MPI_IN_PLACE", "recvbuf": "MPI_IN_PLACE", "buf": "MPI_BOTTOM",
    "buffer": "MPI_BOTTOM", "origin_addr": "MPI_BOTTOM", "result_addr": "MPI_BOTTOM",
    "compare_addr": "MPI_BOTTOM", "inbuf": "MPI_BOTTOM", "outbuf": "MPI_BOTTOM",
    "array_of_errcodes": "MPI_ERRCODES_IGNORE",
    "array_of_argv": "MPI_ARGV_NULL", "argv": "MPI_ARGV_NULL",
    "sourceweights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "destweights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "weights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "array_of_statuses": "MPI_STATUSES_IGNORE",
}


def split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split_sig(args):
    return [tuple(x.strip() for x in a.split(":", 1)) for a in split_args(re.sub(r"\s+", " ", args))]


def items(text):
    out = {}
    for m in re.finditer(r'^pub (unsafe fn|fn) (\w+)\((.*?)\)(\s*->\s*[^{]+?)?\s*\{', text, re.S | re.M):
        kind, name, args, ret = m.groups()
        out[name] = (kind, re.sub(r"\s+", " ", args).strip(), (ret or "").strip())
    return out


def load_surface(old):
    """Every `ffi` name outside the hand-written carried set: {name: (kind, args, ret)}."""
    old_items = {}
    for f in ("functions.rs", "constants.rs"):
        old_items.update(items((pathlib.Path(old) / f).read_text()))
    carried = set()
    fn_src = (here / "functions.rs").read_text()
    carried |= set(re.findall(r"thunk!\((\w+)", fn_src))
    carried |= set(re.findall(r"pub unsafe fn (\w+)", fn_src))
    c_src = (here / "constants.rs").read_text()
    for a, b in re.findall(r"constant!\(\s*(\w+),\s*(\w+),", c_src):
        carried |= {a, b}
    carried |= set(re.findall(r"pub (?:unsafe )?fn (\w+)", c_src))
    return {n: v for n, v in old_items.items() if n not in carried}


def analyze(name, kind, argstr, ret):
    args = split_sig(argstr.rstrip(","))
    ret = ret.replace("->", "").strip()
    flags = []
    for n, t in args:
        if t.startswith("*") and n in SENTINEL_NAMES:
            flags.append(f"{n}: {SENTINEL_NAMES[n]}")
    if name.startswith("RSMPI_"):
        if name in REFUSE:
            return "refuse-candidate", REFUSE[name], flags, {}
        return "constant", "RSMPI_* accessor, not a libmpi call", flags, {}
    if name in REFUSE:
        return "refuse-candidate", REFUSE[name], flags, {}
    if name.startswith("MPIX_"):
        return "other", "MPIX extension, not exported by every library (a missing symbol must stay an UnsupportedMpiCall stub)", flags, {}
    if name in OUTPUT_SENTINELS:
        return "other", OUTPUT_SENTINELS[name], flags, {}
    reasons = {}

    def note(b, r):
        reasons.setdefault(b, []).append(r)

    ret_ok = ret in ("c_int", "c_double", "", "MPI_Aint")
    if not ret_ok:
        note("other", f"return type `{ret}`")
    for n, t in args:
        if "fn(" in t or t.startswith("MPI_") and t.endswith("_function") or "_function>" in t:
            note("callback", f"`{n}` is a function pointer")
        elif re.fullmatch(r"\*(mut|const) MPI_Status", t):
            if re.search(r"statuses|array_of_status|^statuses$", n) or n.startswith("array_of"):
                note("handle-array", f"`{n}` is a status array")
            elif t.startswith("*mut") and "array" not in n and "statuses" not in n:
                note("status-out", f"`{n}` is `*mut MPI_Status` (needs read_status)")
            elif t.startswith("*const"):
                pass  # cs
        elif re.fullmatch(r"\*(mut|const) (MPI_\w+)", t) and t.split()[-1] in HANDLES:
            h = t.split()[-1]
            plural = re.search(r"array|requests|datatypes|comms|types|groups|ops|infos|files|wins", n)
            if t.startswith("*const") or plural or n.startswith("array_of"):
                note("handle-array", f"`{n}: {t}` is a handle array/in-pointer")
            else:
                note("handle-out", f"`{n}: {t}` single-handle pointer")
        elif re.search(r"\*(mut|const) \*(mut|const) MPI_\w+", t):
            note("handle-array", f"`{n}: {t}`")
        elif any(w in re.findall(r"\w+", t) for w in WIDTH):
            w = [w for w in WIDTH if w in re.findall(r"\w+", t)][0]
            note("width", f"`{n}: {t}`")
        elif t in HANDLES:
            pass  # h
        elif t.startswith("MPI_"):
            note("other", f"`{n}: {t}` unknown neutral type")
        elif re.fullmatch(r"\*(mut|const) (c_void|c_int|c_char|c_double|\*mut \*mut c_char|\*mut c_char)|c_int|c_double|c_long|c_uint|c_longlong", t) or t.startswith("*"):
            pass  # v
        else:
            note("other", f"`{n}: {t}`")
    for b in ("callback", "handle-array", "width", "status-out", "other", "handle-out"):
        if b in reasons:
            r = "; ".join(reasons[b])
            if b == "width":
                r += " (Aint/Count/Offset are isize/i64 in every family on 64-bit: passed through)"
            return b, r, flags, reasons
    return "mechanical", "handles, scalars, plain pointers", flags, reasons


def classify(*sig):
    return analyze(*sig)[:3]


def mechanical_thunk(name, argstr, ret):
    """The `thunk!` line for a mechanical function, or None if a type is out of scope."""
    ret = ret.replace("->", "").strip()
    parts = []
    for n, t in split_sig(argstr.rstrip(",")):
        if t in HANDLES:
            parts.append(f"h {n}")
        elif t == "*const MPI_Status":
            parts.append(f"cs {n}")
        elif re.fullmatch(r"(\*(mut|const) )*(c_void|c_int|c_char|c_double|MPI_Aint|MPI_Count|MPI_Offset)|c_int|c_double|MPI_Aint|MPI_Count|MPI_Offset", t):
            parts.append(f"v {n}: {t}")
        else:
            return None
    if ret not in ("c_int", "c_double", "MPI_Aint"):
        return None
    return f"thunk!({name}({', '.join(parts)}) -> {ret});"


def is_generated(name, kind, args, ret, flags=None):
    """Emitted as a `thunk!`: mechanical, or only Aint/Count/Offset wide (never MPI_Fint).
    Sentinel-capable pointer arguments do not block generation (see the generated header)."""
    bucket, _, _, reasons = analyze(name, kind, args, ret)
    if kind != "unsafe fn" or mechanical_thunk(name, args, ret) is None:
        return False
    if bucket == "mechanical":
        return True
    if bucket == "width" and set(reasons) == {"width"}:
        return not any("MPI_Fint" in r for r in reasons["width"]) and not re.search(r"_(c2f|f2c)$", name)
    return False


def render_coverage(surface):
    """The text of gen/coverage.md for `surface` (the output of `load_surface`)."""
    rows = []
    for name, (kind, args, ret) in surface.items():
        b, r, f = classify(name, kind, args, ret)
        # MPI_Fint conversions are not value-identical across families.
        if re.search(r"_(c2f|f2c)$", name) and b != "constant":
            b, r = "width", "MPI_Fint conversion: MPICH Fint==handle int, Open MPI/ABI use a table index; per-family logic"
        gen = "generated" if is_generated(name, kind, args, ret) else "stub"
        rows.append((name, b, r, "; ".join(f), gen))

    counts = {}
    for _, b, _, _, _ in rows:
        counts[b] = counts.get(b, 0) + 1
    order = ["mechanical", "handle-out", "status-out", "handle-array", "width", "callback",
             "constant", "refuse-candidate", "other"]
    ngen = sum(1 for r in rows if r[4] == "generated")
    out = []
    out.append("# Stub coverage classification\n")
    out.append("Generated by `gen/gen_stubs.py` (`gen/classify_stubs.py`) from the `mpi-rt-sys` surface; do not edit.\n")
    out.append(f"Total names outside the hand-written carried set: {len(rows)}"
               f" ({ngen} emitted as `thunk!` in `src/generated_thunks.rs`, the rest panic stubs)\n")
    out.append("| Bucket | Count |\n|---|---|")
    for b in order:
        out.append(f"| {b} | {counts.get(b, 0)} |")
    out.append("\n| Name | Bucket | Reason | Sentinel-capable pointer args | Emitted as |\n|---|---|---|---|---|")
    for name, b, r, f, g in sorted(rows, key=lambda x: (order.index(x[1]), x[0])):
        out.append(f"| {name} | {b} | {r.replace('|', '/')} | {f} | {g} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render_coverage(load_surface(sys.argv[1])))
