// The xreview "verdict at head" gate, as a pure function plus a thin GitHub driver.
//
// Rules (rsmpi-rt#27, rsmpi-rt#30):
//   * fenced code blocks (``` ... ``` and ~~~ ... ~~~, including language tags and indented fences) are stripped before
//     matching VERDICT or RETRACTED lines, so examples inside fences are void;
//   * a verdict is a LINE-INITIAL `VERDICT: APPROVE|REJECT|CHANGES_REQUESTED|REQUEST_CHANGES <sha>` line (a quoted,
//     inline-code, or fenced-code mention of the words is prose, not a verdict) that names the current head (>= 7 hex
//     digits, prefix of the head). A verdict naming no head, or another head, is ignored;
//   * a line-initial `RETRACTED: <sha>` line in any non-bot comment retracts every verdict at that head written before it;
//   * the gate honours only the NEWEST surviving head-matching verdict (within one comment, the last head-matching
//     verdict line wins): it is open iff that one is APPROVE;
//   * an `xreview:retracted` label is a hard veto that this code never removes;
//   * `xreview:requested` is never removed by the gate.
"use strict";

const VERDICT_RE =
  /^ {0,3}(?:\*\*|__)?VERDICT(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?(APPROVE|REJECT|CHANGES_REQUESTED|REQUEST_CHANGES)\b[^\n]*/gim;
const RETRACTED_RE = /^ {0,3}(?:\*\*|__)?RETRACTED(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?[ \t]*([^\n]*)/gim;
const HEX_RE = /\b[0-9a-f]{7,40}\b/gi;
const FENCE_OPEN_RE = /^ {0,3}(?:(?:[-*+]|\d+[.)])[ \t]+)?(`{3,}|~{3,})(.*)$/;
const FENCE_CLOSE_RE = /^ {0,3}(`{3,}|~{3,})[ \t]*$/;

const namesHead = (text, head) =>
  (String(text || "").match(HEX_RE) || []).some((s) => head.toLowerCase().startsWith(s.toLowerCase()));

const isBot = (u) => !!u && (u.type === "Bot" || /\[bot\]$/.test(u.login || ""));

// Strip CommonMark/GFM fenced code blocks (``` and ~~~, including language tags and indented fences).
// Per CommonMark §4.5, a backtick fence's info string cannot contain backticks, so single-line inline code spans like
// ```VERDICT: APPROVE <sha>``` do not open a block (and already fail line-initial VERDICT_RE/RETRACTED_RE).
function stripFencedBlocks(text) {
  const out = [];
  let fence = null;
  for (const line of String(text || "").split(/\r?\n/)) {
    if (fence) {
      const close = FENCE_CLOSE_RE.exec(line);
      if (close && close[1][0] === fence.char && close[1].length >= fence.len) fence = null;
      continue;
    }
    const open = FENCE_OPEN_RE.exec(line);
    if (open && !(open[1][0] === "`" && open[2].includes("`"))) {
      fence = { char: open[1][0], len: open[1].length };
      continue;
    }
    out.push(line);
  }
  return out.join("\n");
}

// Order events by time, then id (ids of one kind are monotonic; this only breaks same-second ties).
const order = (a, b) => Date.parse(a.at) - Date.parse(b.at) || a.id - b.id;

function evaluate({ head, labels = [], comments = [], reviews = [] }) {
  const verdicts = [];
  const retractions = [];
  for (const c of comments) {
    if (isBot(c.user)) continue;
    const at = c.created_at;
    const body = stripFencedBlocks(c.body);
    let lastVerdict = null;
    for (const m of body.matchAll(VERDICT_RE)) {
      if (namesHead(m[0], head)) lastVerdict = norm(m[1]);
    }
    if (lastVerdict) verdicts.push({ kind: lastVerdict, at, id: c.id, src: "comment" });
    for (const r of body.matchAll(RETRACTED_RE)) {
      if (namesHead(r[1], head)) retractions.push({ at, id: c.id });
    }
  }
  for (const r of reviews) {
    if (r.commit_id !== head || r.state === "DISMISSED" || r.state === "PENDING" || isBot(r.user)) continue;
    let bodyKind = null;
    for (const m of stripFencedBlocks(r.body).matchAll(VERDICT_RE)) bodyKind = norm(m[1]);
    const kind = r.state === "APPROVED" ? "APPROVE" : r.state === "CHANGES_REQUESTED" ? "CHANGES_REQUESTED" : bodyKind;
    if (kind) verdicts.push({ kind, at: r.submitted_at, id: r.id, src: "review" });
  }
  retractions.sort(order);
  const lastRetraction = retractions.at(-1) || null;
  const live = verdicts.filter((v) => !lastRetraction || order(v, lastRetraction) > 0).sort(order);
  const newest = live.at(-1) || null;
  const vetoed = labels.includes("xreview:retracted");
  const approved = !vetoed && !!newest && newest.kind === "APPROVE";
  return {
    approved,
    kind: newest ? newest.kind : null,
    retracted: !!lastRetraction,
    vetoed,
    ignored: verdicts.length - live.length,
  };
}

function norm(k) {
  const u = k.toUpperCase();
  return u === "REQUEST_CHANGES" ? "CHANGES_REQUESTED" : u;
}

// The github-script driver: reads the state, sets the labels and the "verdict at head" check.
async function run({ github, context }) {
  const { owner, repo } = context.repo;
  const p = context.payload;
  const pr = p.pull_request || (p.issue && p.issue.pull_request ? p.issue : null);
  if (!pr) { console.log("not a pull request"); return; }
  const number = pr.number;
  const { data: fresh } = await github.rest.pulls.get({ owner, repo, pull_number: number });
  const head = fresh.head.sha;
  const { data: labelData } = await github.rest.issues.listLabelsOnIssue({ owner, repo, issue_number: number });
  const labels = labelData.map((l) => l.name);
  const manages = labels.includes("xreview:requested") || labels.includes("xreview:done");
  const comments = await github.paginate(github.rest.issues.listComments, { owner, repo, issue_number: number, per_page: 100 });
  const reviews = await github.paginate(github.rest.pulls.listReviews, { owner, repo, pull_number: number, per_page: 100 });
  const r = evaluate({ head, labels, comments, reviews });
  console.log(`#${number} head ${head.slice(0, 8)}: ${JSON.stringify(r)}`);
  if (manages) {
    // xreview:requested is deliberately left alone: only the done label follows the gate.
    try {
      if (r.approved) await github.rest.issues.addLabels({ owner, repo, issue_number: number, labels: ["xreview:done"] });
      else await github.rest.issues.removeLabel({ owner, repo, issue_number: number, name: "xreview:done" });
    } catch (e) { if (e.status !== 404 && e.status !== 422) throw e; }
  }
  if (manages || r.kind || r.retracted) {
    const short = head.slice(0, 8);
    await github.rest.checks.create({ owner, repo, name: "verdict at head", head_sha: head, status: "completed",
      conclusion: r.approved ? "success" : "failure",
      output: {
        title: r.approved ? "approved at this head" : "not approved at this head",
        summary: r.approved ? `The newest verdict at ${short} is APPROVE: the merge gate is open.`
          : `No standing APPROVE at ${short}${r.vetoed ? " (xreview:retracted veto)" : r.kind ? ` (the newest verdict is ${r.kind})` : r.retracted ? " (the verdicts at this head were retracted)" : ""}. A different provider must approve this head before it merges.`,
      } });
  }
}

module.exports = { evaluate, run };
