// The xreview "verdict at head" gate, as a pure function plus a thin GitHub driver.
//
// Rules (rsmpi-rt#27):
//   * a verdict is a LINE-INITIAL `VERDICT: APPROVE|REJECT|CHANGES_REQUESTED|REQUEST_CHANGES <sha>` line (a quoted or
//     inline-code mention of the words is prose, not a verdict) that names the current head (>= 7 hex digits, prefix of
//     the head). A verdict naming no head, or another head, is ignored;
//   * a line-initial `RETRACTED: <sha>` line in any non-bot comment retracts every verdict at that head written before it;
//   * the gate honours only the NEWEST surviving head-matching verdict: it is open iff that one is APPROVE;
//   * an `xreview:retracted` label is a hard veto that this code never removes;
//   * `xreview:requested` is never removed by the gate.
"use strict";

const VERDICT_RE =
  /^[ \t]*(?:\*\*|__)?VERDICT(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?(APPROVE|REJECT|CHANGES_REQUESTED|REQUEST_CHANGES)\b[^\n]*/im;
const RETRACTED_RE = /^[ \t]*(?:\*\*|__)?RETRACTED(?:\*\*|__)?[ \t]*:[ \t]*(?:\*\*|__)?[ \t]*([^\n]*)/gim;
const HEX_RE = /\b[0-9a-f]{7,40}\b/gi;

const namesHead = (text, head) =>
  (String(text || "").match(HEX_RE) || []).some((s) => head.toLowerCase().startsWith(s.toLowerCase()));

const isBot = (u) => !!u && (u.type === "Bot" || /\[bot\]$/.test(u.login || ""));

// Order events by time, then id (ids of one kind are monotonic; this only breaks same-second ties).
const order = (a, b) => Date.parse(a.at) - Date.parse(b.at) || a.id - b.id;

function evaluate({ head, labels = [], comments = [], reviews = [] }) {
  const verdicts = [];
  const retractions = [];
  for (const c of comments) {
    if (isBot(c.user)) continue;
    const at = c.created_at;
    const m = VERDICT_RE.exec(String(c.body || ""));
    if (m && namesHead(m[0], head)) verdicts.push({ kind: norm(m[1]), at, id: c.id, src: "comment" });
    for (const r of String(c.body || "").matchAll(RETRACTED_RE)) {
      if (namesHead(r[1], head)) retractions.push({ at, id: c.id });
    }
  }
  for (const r of reviews) {
    if (r.commit_id !== head || r.state === "DISMISSED" || r.state === "PENDING" || isBot(r.user)) continue;
    const m = VERDICT_RE.exec(String(r.body || ""));
    const kind = r.state === "APPROVED" ? "APPROVE" : r.state === "CHANGES_REQUESTED" ? "CHANGES_REQUESTED" : m ? norm(m[1]) : null;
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
