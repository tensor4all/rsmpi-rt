// Run: node --test ci/xreview/
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { evaluate } = require("./gate.js");

const pr23 = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures", "pr23-1a03dfa7.json"), "utf8"));
const HEAD = pr23.head;
const OLD = "0123456789abcdef0123456789abcdef01234567";
let nextId = 9000000000;
const comment = (body, at, extra = {}) => ({ id: nextId++, created_at: at, user: { login: "someone", type: "User" }, body, ...extra });
const ev = (over = {}) => evaluate({ head: HEAD, labels: pr23.labels, comments: pr23.comments, reviews: [], ...over });

test("pinned #23 timeline as it stands: the two void APPROVEs still read green (no RETRACTED marker yet)", () => {
  // Documents the gap: the retraction prose has no marker, so the gate cannot know. Fixture ids 3 and 5 are the APPROVEs.
  const r = ev();
  assert.strictEqual(r.approved, true);
  assert.strictEqual(r.kind, "APPROVE");
  // ...and prose mentions of `VERDICT: APPROVE` in the retraction comments are NOT verdicts: only 2 verdicts exist.
  assert.strictEqual(r.ignored, 0);
});

test("pinned #23 timeline + a RETRACTED marker after the second APPROVE: red, and xreview:requested is untouched", () => {
  const marker = comment(`RETRACTED: ${HEAD.slice(0, 8)}\nBoth VERDICT: APPROVE comments at this head are void.`, "2026-12-06T10:00:00Z");
  const r = ev({ comments: [...pr23.comments, marker] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.retracted, true);
  assert.strictEqual(r.kind, null);
  assert.strictEqual(r.ignored, 2);
  assert.deepStrictEqual(pr23.labels, ["xreview:requested"]);
});

test("a RETRACTED marker with a full-length sha works; one for another head does not", () => {
  const full = comment(`RETRACTED: ${HEAD}`, "2026-12-06T10:00:00Z");
  assert.strictEqual(ev({ comments: [...pr23.comments, full] }).approved, false);
  const other = comment(`RETRACTED: ${OLD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  assert.strictEqual(ev({ comments: [...pr23.comments, other] }).approved, true);
});

test("a new APPROVE after the retraction reopens the gate; a REJECT after it keeps it shut", () => {
  const marker = comment(`RETRACTED: ${HEAD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  const ok = comment(`VERDICT: APPROVE at ${HEAD.slice(0, 8)}`, "2026-12-06T11:00:00Z");
  assert.strictEqual(ev({ comments: [...pr23.comments, marker, ok] }).approved, true);
  const no = comment(`VERDICT: REJECT at ${HEAD.slice(0, 8)}`, "2026-12-06T12:00:00Z");
  assert.strictEqual(ev({ comments: [...pr23.comments, marker, ok, no] }).approved, false);
});

test("only the newest head-matching verdict counts: APPROVE then CHANGES_REQUESTED is red", () => {
  const a = comment(`VERDICT: APPROVE at ${HEAD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  const c = comment(`VERDICT: CHANGES_REQUESTED at ${HEAD.slice(0, 8)}`, "2026-12-06T10:05:00Z");
  const r = evaluate({ head: HEAD, comments: [a, c] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.kind, "CHANGES_REQUESTED");
});

test("APPROVEs at an older head, or naming no head, are ignored", () => {
  const old = comment(`VERDICT: APPROVE at ${OLD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  const bare = comment("VERDICT: APPROVE", "2026-12-06T10:01:00Z");
  const r = evaluate({ head: HEAD, comments: [old, bare] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.kind, null);
  // an older-head APPROVE written after a head-matching REJECT does not displace it
  const rej = comment(`VERDICT: REJECT at ${HEAD.slice(0, 8)}`, "2026-12-06T09:00:00Z");
  assert.strictEqual(evaluate({ head: HEAD, comments: [rej, old] }).kind, "REJECT");
});

test("prose, quotes and inline code are not verdicts or markers", () => {
  const prose = comment(`> VERDICT: APPROVE at ${HEAD.slice(0, 8)}\nThe \`VERDICT: APPROVE at ${HEAD.slice(0, 8)}\` line is void.\nnot RETRACTED: ${HEAD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  const r = evaluate({ head: HEAD, comments: [prose] });
  assert.strictEqual(r.kind, null);
  assert.strictEqual(r.retracted, false);
});

test("bot comments are ignored", () => {
  const bot = comment(`VERDICT: APPROVE at ${HEAD.slice(0, 8)}`, "2026-12-06T10:00:00Z", { user: { login: "github-actions[bot]", type: "Bot" } });
  assert.strictEqual(evaluate({ head: HEAD, comments: [bot] }).approved, false);
});

test("xreview:retracted label is a hard veto even over a fresh APPROVE", () => {
  const ok = comment(`VERDICT: APPROVE at ${HEAD.slice(0, 8)}`, "2026-12-06T10:00:00Z");
  const r = evaluate({ head: HEAD, labels: ["xreview:requested", "xreview:retracted"], comments: [ok] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.vetoed, true);
});

test("formal reviews count only at the current head; DISMISSED ones not at all", () => {
  const rv = (state, commit_id, at, id) => ({ id, state, commit_id, submitted_at: at, body: "", user: { login: "r", type: "User" } });
  assert.strictEqual(evaluate({ head: HEAD, reviews: [rv("APPROVED", HEAD, "2026-12-06T10:00:00Z", 1)] }).approved, true);
  assert.strictEqual(evaluate({ head: HEAD, reviews: [rv("APPROVED", OLD, "2026-12-06T10:00:00Z", 1)] }).approved, false);
  assert.strictEqual(evaluate({ head: HEAD, reviews: [rv("DISMISSED", HEAD, "2026-12-06T10:00:00Z", 1)] }).approved, false);
  const approve = rv("APPROVED", HEAD, "2026-12-06T10:00:00Z", 1);
  const changes = rv("CHANGES_REQUESTED", HEAD, "2026-12-06T10:30:00Z", 2);
  assert.strictEqual(evaluate({ head: HEAD, reviews: [approve, changes] }).approved, false);
});

test("fenced VERDICT: APPROVE with no real verdict stays unapproved", () => {
  const short = HEAD.slice(0, 8);
  const cases = [
    ["bare backtick fence", `\`\`\`\nVERDICT: APPROVE ${short}\n\`\`\``],
    ["language-tagged backtick fence", `\`\`\`markdown\nVERDICT: APPROVE ${short}\n\`\`\``],
    ["mermaid-tagged fence", `\`\`\`mermaid\nVERDICT: APPROVE ${short}\n\`\`\``],
    ["inline triple-backtick fence", `\`\`\`VERDICT: APPROVE ${short}\`\`\``],
    ["tilde fence", `~~~\nVERDICT: APPROVE ${short}\n~~~`],
    ["language-tagged tilde fence", `~~~text\nVERDICT: APPROVE ${short}\n~~~`],
    ["indented fence and indented line", `  \`\`\`text\n  VERDICT: APPROVE ${short}\n  \`\`\``],
    ["list-item fenced block", `- \`\`\`\n  VERDICT: APPROVE ${short}\n  \`\`\``],
    ["nested 4-backtick fence", `\`\`\`\`markdown\n\`\`\`\nVERDICT: APPROVE ${short}\n\`\`\`\n\`\`\`\``],
    ["unclosed fence", `\`\`\`\nVERDICT: APPROVE ${short}`],
    ["CRLF inside fence", `\`\`\`text\r\nVERDICT: APPROVE ${short}\r\n\`\`\``],
  ];
  for (const [label, body] of cases) {
    const r = evaluate({ head: HEAD, comments: [comment(body, "2026-12-06T10:00:00Z")] });
    assert.strictEqual(r.approved, false, `${label}: should not approve`);
    assert.strictEqual(r.kind, null, `${label}: should produce no verdict`);
  }
});

test("fenced verdict followed by a real APPROVE below it approves", () => {
  const short = HEAD.slice(0, 8);
  const cases = [
    ["bare fence + real APPROVE", `\`\`\`\nVERDICT: REJECT ${short}\n\`\`\`\n\nVERDICT: APPROVE ${short}`],
    ["language-tagged fence + real APPROVE", `\`\`\`text\nVERDICT: REJECT ${short}\n\`\`\`\n\nVERDICT: APPROVE ${short}`],
    ["inline fence + real APPROVE", `\`\`\`VERDICT: REJECT ${short}\`\`\`\n\nVERDICT: APPROVE ${short}`],
    ["tilde fence + real APPROVE", `~~~text\nVERDICT: REJECT ${short}\n~~~\nVERDICT: APPROVE ${short}`],
    ["indented fence + real APPROVE", `  \`\`\`markdown\n  VERDICT: REJECT ${short}\n  \`\`\`\nVERDICT: APPROVE ${short}`],
  ];
  for (const [label, body] of cases) {
    const r = evaluate({ head: HEAD, comments: [comment(body, "2026-12-06T10:00:00Z")] });
    assert.strictEqual(r.approved, true, `${label}: should approve`);
    assert.strictEqual(r.kind, "APPROVE", `${label}: kind should be APPROVE`);
  }
});

test("multiple verdicts in one comment: last head-matching line wins", () => {
  const short = HEAD.slice(0, 8);
  const oldShort = OLD.slice(0, 8);

  const approveThenReject = comment(`VERDICT: APPROVE ${short}\nVERDICT: REJECT ${short}`, "2026-12-06T10:00:00Z");
  const r1 = evaluate({ head: HEAD, comments: [approveThenReject] });
  assert.strictEqual(r1.approved, false);
  assert.strictEqual(r1.kind, "REJECT");

  const rejectThenApprove = comment(`VERDICT: REJECT ${short}\nVERDICT: APPROVE ${short}`, "2026-12-06T10:00:00Z");
  const r2 = evaluate({ head: HEAD, comments: [rejectThenApprove] });
  assert.strictEqual(r2.approved, true);
  assert.strictEqual(r2.kind, "APPROVE");

  // Earlier verdict at another head does not shadow a later head-matching verdict in the same comment.
  const oldThenHead = comment(`VERDICT: REJECT ${oldShort}\nVERDICT: APPROVE ${short}`, "2026-12-06T10:00:00Z");
  const r3 = evaluate({ head: HEAD, comments: [oldThenHead] });
  assert.strictEqual(r3.approved, true);
  assert.strictEqual(r3.kind, "APPROVE");

  // Later verdict at another head is ignored and does not displace an earlier head-matching verdict.
  const headThenOld = comment(`VERDICT: APPROVE ${short}\nVERDICT: REJECT ${oldShort}`, "2026-12-06T10:00:00Z");
  const r4 = evaluate({ head: HEAD, comments: [headThenOld] });
  assert.strictEqual(r4.approved, true);
  assert.strictEqual(r4.kind, "APPROVE");
});

test("fenced RETRACTED does not retract; real RETRACTED after an inline fence does", () => {
  const short = HEAD.slice(0, 8);
  const ok = comment(`VERDICT: APPROVE ${short}`, "2026-12-06T10:00:00Z");
  const fencedCases = [
    ["bare backtick fence", `\`\`\`\nRETRACTED: ${short}\n\`\`\``],
    ["language-tagged fence", `\`\`\`text\nRETRACTED: ${short}\n\`\`\``],
    ["inline triple-backtick fence", `\`\`\`RETRACTED: ${short}\`\`\``],
    ["tilde fence", `~~~text\nRETRACTED: ${short}\n~~~`],
    ["indented fence", `  \`\`\`\n  RETRACTED: ${short}\n  \`\`\``],
  ];
  for (const [label, body] of fencedCases) {
    const r = evaluate({ head: HEAD, comments: [ok, comment(body, "2026-12-06T10:05:00Z")] });
    assert.strictEqual(r.approved, true, `${label}: fenced RETRACTED should not retract`);
    assert.strictEqual(r.retracted, false, `${label}: retracted flag should stay false`);
    assert.strictEqual(r.kind, "APPROVE", `${label}: APPROVE should remain active`);
  }

  const inlineThenReal = comment(`\`\`\`RETRACTED: ${short}\`\`\`\nRETRACTED: ${short}`, "2026-12-06T10:05:00Z");
  const r = evaluate({ head: HEAD, comments: [ok, inlineThenReal] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.retracted, true);
});

test("COMMENTED review body also strips fences and uses the last verdict line", () => {
  const short = HEAD.slice(0, 8);
  const rv = (body, at, id) => ({ id, state: "COMMENTED", commit_id: HEAD, submitted_at: at, body, user: { login: "r", type: "User" } });

  const fencedOnly = rv(`\`\`\`text\nVERDICT: APPROVE ${short}\n\`\`\``, "2026-12-06T10:00:00Z", 1);
  assert.strictEqual(evaluate({ head: HEAD, reviews: [fencedOnly] }).approved, false);

  const twoLines = rv(`VERDICT: APPROVE ${short}\nVERDICT: REJECT ${short}`, "2026-12-06T10:00:00Z", 2);
  const r = evaluate({ head: HEAD, reviews: [twoLines] });
  assert.strictEqual(r.approved, false);
  assert.strictEqual(r.kind, "REJECT");
});

test("CommonMark indentation: a 4+-space line inside a fence cannot close it; 4-space-indented code is not a verdict", () => {
  const short = HEAD.slice(0, 8);
  const cases = [
    ["nested fence indented 5 spaces does not close the outer fence", `\`\`\`\n     \`\`\`\nVERDICT: APPROVE ${short}\n\`\`\``],
    ["nested tilde fence indented 4 spaces does not close the outer fence", `~~~\n    ~~~\nVERDICT: APPROVE ${short}\n~~~`],
    ["4-space-indented fence containing an indented verdict", `    \`\`\`\n    VERDICT: APPROVE ${short}\n    \`\`\``],
    ["indented code block verdict", `text\n\n    VERDICT: APPROVE ${short}`],
  ];
  for (const [label, body] of cases) {
    const r = evaluate({ head: HEAD, comments: [comment(body, "2026-12-06T10:00:00Z")] });
    assert.strictEqual(r.approved, false, `${label}: should not approve`);
    assert.strictEqual(r.kind, null, `${label}: should produce no verdict`);
  }
  // 4-space-indented RETRACTED inside a fence closed by a 5-space nested fence must not retract.
  const ap = comment(`VERDICT: APPROVE ${short}`, "2026-12-06T10:00:00Z");
  const fakeRetract = comment(`\`\`\`\n     \`\`\`\nRETRACTED: ${short}\n\`\`\``, "2026-12-06T11:00:00Z");
  assert.strictEqual(evaluate({ head: HEAD, comments: [ap, fakeRetract] }).approved, true);
  // up to 3 spaces of indentation is still a verdict / fence.
  const r3 = evaluate({ head: HEAD, comments: [comment(`   VERDICT: APPROVE ${short}`, "2026-12-06T10:00:00Z")] });
  assert.strictEqual(r3.approved, true);
});
