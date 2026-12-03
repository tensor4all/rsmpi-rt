#!/usr/bin/env python3
"""Classify every panic stub in src/stubs.rs into a coverage bucket.

Usage: python3 gen/classify_stubs.py > gen/coverage.md

Buckets (hardest wins): callback > handle-array > width > status-out > handle-out >
mechanical. `constant` (RSMPI_* accessors) and `refuse-candidate` (maintainer decision,
candidate only) are decided first. A separate column flags pointer arguments that can carry a
per-family sentinel (MPI_IN_PLACE, MPI_BOTTOM, ...), which must not be passed through
unchanged.
"""
import pathlib, re, sys

here = pathlib.Path(__file__).resolve().parent.parent / "src"
text = (here / "stubs.rs").read_text()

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


stubs = []
for m in re.finditer(r'^pub (unsafe fn|fn) (\w+)\((.*?)\)\s*(->\s*[^{]+?)?\s*\{', text, re.S | re.M):
    kind, name, args, ret = m.groups()
    arglist = []
    for a in split_args(re.sub(r"\s+", " ", args)):
        n, t = a.split(":", 1)
        arglist.append((n.strip(), t.strip()))
    stubs.append((name, kind, arglist, (ret or "").replace("->", "").strip()))


def classify(name, kind, args, ret):
    flags = []
    for n, t in args:
        if t.startswith("*") and n in SENTINEL_NAMES:
            flags.append(f"{n}: {SENTINEL_NAMES[n]}")
    if name.startswith("RSMPI_"):
        return "constant", "RSMPI_* accessor, not a libmpi call", flags
    if name in REFUSE:
        return "refuse-candidate", REFUSE[name], flags
    reasons = {}

    def note(b, r):
        reasons.setdefault(b, []).append(r)

    ret_ok = ret in ("c_int", "c_double", "")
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
                r += " (same width in all families on 64-bit Linux: Aint/Count/Offset 64-bit, Fint int; "
                r += "carried by value without conversion, check c2f/f2c separately)"
            return b, r, flags
    return "mechanical", "handles, scalars, plain pointers", flags


rows = []
for s in stubs:
    b, r, f = classify(*s)
    # MPI_Fint-bearing handle conversion functions are not value-identical across families.
    if re.search(r"_(c2f|f2c)$", s[0]) and b != "constant":
        b, r = "width", "MPI_Fint conversion: MPICH Fint==handle int, Open MPI/ABI use a table index; per-family logic"
    rows.append((s[0], b, r, "; ".join(f)))

counts = {}
for _, b, _, _ in rows:
    counts[b] = counts.get(b, 0) + 1
order = ["mechanical", "handle-out", "status-out", "handle-array", "width", "callback",
         "constant", "refuse-candidate", "other"]
print("# Stub coverage classification\n")
print("Generated by `gen/classify_stubs.py` from `src/stubs.rs`; do not edit.\n")
print(f"Total stubs: {len(rows)}\n")
print("| Bucket | Count |\n|---|---|")
for b in order:
    print(f"| {b} | {counts.get(b, 0)} |")
print("\n| Name | Bucket | Reason | Sentinel-capable pointer args |\n|---|---|---|---|")
for name, b, r, f in sorted(rows, key=lambda x: (order.index(x[1]), x[0])):
    print(f"| {name} | {b} | {r.replace('|', '/')} | {f} |")
