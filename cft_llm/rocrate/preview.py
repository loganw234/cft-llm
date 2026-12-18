"""Self-contained static HTML5 RO-Crate 1.2 preview generator (`ro-crate-preview.html`)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .audits import ParsedAuditReport
from .schema import AuthorMetadata, DEFAULT_REPO_URL, MANDATORY_CLAIM_IDS, RO_CRATE_VERSION


def _h(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_bytes(n: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(n)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def _verdict_badge(verdict: str) -> str:
    cls_map = {
        "PASS": "badge-pass",
        "SUPPORTED": "badge-pass",
        "PASS_WITH_CAVEATS": "badge-warn",
        "PARTIALLY_SUPPORTED": "badge-warn",
        "NEEDS_REVISION": "badge-rev",
        "FAIL": "badge-fail",
        "REFUTED": "badge-fail",
        "UNVERIFIABLE": "badge-muted",
    }
    cls = cls_map.get(verdict, "badge-muted")
    return f'<span class="badge {cls}">{_h(verdict)}</span>'


def _load_headline_rows(crate_dir: Path) -> list[dict[str, str]]:
    """Read key benchmark_v2 8k headline metrics directly from packaged docs/cloud_v2_results.json."""
    cloud_path = crate_dir / "source" / "cft-llm" / "docs" / "cloud_v2_results.json"
    if not cloud_path.is_file():
        return []
    try:
        data = json.loads(cloud_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    wanted = [
        ("eval_multiseed", "qwen3-1.7b", "base", "base", 8192, "Qwen3-1.7B base (control)"),
        ("eval_multiseed", "qwen3-1.7b", "combined", "grpo", 8192, "Qwen3-1.7B combined GRPO v1"),
        ("eval_multiseed", "qwen3-4b", "base", "base", 8192, "Qwen3-4B base (control)"),
        ("eval_multiseed", "qwen3-4b", "combined", "sft", 8192, "Qwen3-4B combined SFT"),
        ("eval_multiseed", "qwen3-4b", "combined", "star", 8192, "Qwen3-4B combined STaR (#1 pass@1)"),
        ("eval_multiseed", "qwen3-4b", "combined", "grpo", 8192, "Qwen3-4B combined GRPO v1"),
        ("eval_multiseed", "qwen3-4b", "combined", "grpo-v2", 8192, "Qwen3-4B combined GRPO v2 (#1 pass@5)"),
        ("eval_multiseed", "qwen3-8b", "base", "base", 8192, "Qwen3-8B zero-shot (scaling anchor)"),
        ("eval_multiseed", "qwen3-14b", "base", "base", 8192, "Qwen3-14B zero-shot (scaling anchor)"),
        ("eval_multiseed", "qwen4-35b-a3b-bf16", "base", "base", 8192, "Qwen4-35B-A3B BF16 (audited)"),
    ]
    lookup: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for g in data.get("groups", []):
        key = (
            str(g.get("phase")),
            str(g.get("model_key")),
            str(g.get("arm")),
            str(g.get("stage")),
            int(g.get("max_new_tokens", 0)),
        )
        lookup[key] = g

    rows: list[dict[str, str]] = []
    for phase, mk, arm, stage, tok, label in wanted:
        g = lookup.get((phase, mk, arm, stage, tok))
        if not g:
            continue
        p1 = g["overall_pass_rate"]
        rew = g["overall_mean_reward"]
        pk = g.get("pass_at_k") or {}
        p5 = pk.get("pass@5")
        p5_str = f"{100.0 * float(p5):.1f}%" if p5 is not None else "—"
        rows.append(
            {
                "label": label,
                "seeds": str(g.get("n_seeds", "")),
                "pass1": f"{100.0 * float(p1['mean']):.1f} ± {100.0 * float(p1['std']):.1f}%",
                "pass5": p5_str,
                "reward": f"{float(rew['mean']):.3f}",
                "cftl": f"{100.0 * float(g['cftl_pass_rate']['mean']):.1f}%",
                "cfta": f"{100.0 * float(g['cfta_pass_rate']['mean']):.1f}%",
            }
        )
    return rows


def render_preview_html(
    *,
    crate_dir: Path,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    doi: str | None,
    payload_manifest: dict[str, Any],
    crate_manifest_sha256_placeholder: str | None,
    audits: list[ParsedAuditReport],
) -> str:
    """Render a clean, standalone HTML5 `ro-crate-preview.html` landing page."""
    payload_sha = payload_manifest["payload_manifest_sha256"]
    core_sha = payload_manifest.get("core_experiment_sha256", "—")
    cft_llm_commit = payload_manifest["cft_llm_commit"]
    cft_fp256_commit = payload_manifest["cft_fp256_commit"]
    paper_sha = (
        payload_manifest.get("files", {})
        .get("source/cft-llm/docs/cft-llm.pdf", {})
        .get("sha256", "—")
    )

    email_links = ", ".join(
        f'<a href="mailto:{_h(e)}">{_h(e)}</a>' for e in author.emails
    )
    orcid_html = (
        f' · ORCID <a href="{_h(author.entity_id)}">{_h(author.entity_id)}</a>'
        if author.orcid
        else ""
    )
    doi_html = (
        f'<div><strong>DOI:</strong> <a href="{_h(doi)}">{_h(doi)}</a></div>'
        if doi
        else ""
    )

    # Audit section HTML
    if not audits:
        audit_section_html = f"""
        <div class="callout">
          <strong>Status: Pre-Publication Candidate — Awaiting Frontier-Model Audits</strong>
          <p>
            No completed <code>*.audit.md</code> reports are registered in <code>audits/reports/</code> yet.
            To run an independent adversarial audit, hand this crate alongside
            <a href="audits/AUDITOR_INSTRUCTIONS.md"><code>audits/AUDITOR_INSTRUCTIONS.md</code></a> and
            <a href="audits/AUDIT_TEMPLATE.md"><code>audits/AUDIT_TEMPLATE.md</code></a> to each frontier model.
            Each report must pin both digests from <code>payload_manifest.json</code>:
          </p>
          <pre><code>audited_payload_sha256: {_h(payload_sha)}
audited_core_sha256:    {_h(core_sha)}</code></pre>
          <p>
            After saving reports under <code>audits/reports/&lt;date&gt;-&lt;model&gt;.audit.md</code>, seal them into
            <code>ro-crate-metadata.json</code> via
            <code>PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate register-audits . --zip</code>.
          </p>
        </div>
        """
    else:
        rows_html: list[str] = []
        for a in audits:
            fm = a.frontmatter
            aud = fm["auditor"]
            sev = a.severity_counts
            pin_ok = fm["target"]["audited_payload_sha256"] == payload_sha
            core_ok = fm["target"].get("audited_core_sha256") == core_sha
            audited_prof = aud["execution_capabilities"]["crate_profile_audited"]
            if pin_ok:
                pin_badge = f'<span class="badge badge-pass">EXACT PIN ({_h(audited_prof)})</span>'
            elif core_ok and audited_prof == "audit" and crate_profile == "full":
                pin_badge = '<span class="badge badge-pass">CORE PIN (audit→full)</span>'
            else:
                pin_badge = '<span class="badge badge-fail">STALE PIN</span>'
            rows_html.append(
                "<tr>"
                f"<td><strong>{_h(aud['model_name'])}</strong><br><span class='muted'>{_h(aud['provider'])} · <code>{_h(aud['model_id'])}</code></span></td>"
                f"<td>{_h(fm['audit_date'])}</td>"
                f"<td>{_verdict_badge(a.overall_verdict)}</td>"
                f"<td><code>{_h(fm['reproducibility_verdict'])}</code></td>"
                f"<td>C:{sev['CRITICAL']} M:{sev['MAJOR']} Mod:{sev['MODERATE']} Min:{sev['MINOR']} I:{sev['INFO']}</td>"
                f"<td>{pin_badge}</td>"
                f"<td><a href=\"{_h(a.rel_posix)}\">Report</a></td>"
                "</tr>"
            )

        # Cross-model claim consensus matrix
        header_cols = "".join(
            f"<th>{_h(a.frontmatter['auditor']['model_name'])}</th>" for a in audits
        )
        matrix_rows: list[str] = []
        for cid in MANDATORY_CLAIM_IDS:
            cells = []
            for a in audits:
                cmap = {
                    c["claim_id"]: c["status"]
                    for c in a.frontmatter["claim_verifications"]
                }
                cells.append(f"<td>{_verdict_badge(cmap.get(cid, 'UNVERIFIABLE'))}</td>")
            matrix_rows.append(
                f"<tr><td><code>{_h(cid)}</code></td>{''.join(cells)}</tr>"
            )

        audit_section_html = f"""
        <table>
          <thead>
            <tr>
              <th>Frontier Model</th>
              <th>Date</th>
              <th>Overall Verdict</th>
              <th>Reproducibility</th>
              <th>Findings</th>
              <th>Payload Binding</th>
              <th>Artifact</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
        <h3>Cross-Model Claim Consensus Matrix (<code>C-01</code>–<code>C-10</code>)</h3>
        <table>
          <thead><tr><th>Claim</th>{header_cols}</tr></thead>
          <tbody>{''.join(matrix_rows)}</tbody>
        </table>
        """

    headline_rows = _load_headline_rows(crate_dir)
    if headline_rows:
        hl_body = "".join(
            "<tr>"
            f"<td>{_h(r['label'])}</td>"
            f"<td class='num'>{_h(r['seeds'])}</td>"
            f"<td class='num'><strong>{_h(r['pass1'])}</strong></td>"
            f"<td class='num'>{_h(r['pass5'])}</td>"
            f"<td class='num'>{_h(r['reward'])}</td>"
            f"<td class='num'>{_h(r['cftl'])}</td>"
            f"<td class='num'>{_h(r['cfta'])}</td>"
            "</tr>"
            for r in headline_rows
        )
        headline_html = f"""
        <section>
          <h2>Headline <code>benchmark_v2</code> Results (90 Tasks, 8,192-Token Cap, 5 Seeds)</h2>
          <p class="muted">Generated mechanically from <a href="source/cft-llm/docs/cloud_v2_results.json"><code>source/cft-llm/docs/cloud_v2_results.json</code></a>.</p>
          <table>
            <thead>
              <tr>
                <th>Model / Arm</th>
                <th class="num">Seeds</th>
                <th class="num">pass@1 (± SD)</th>
                <th class="num">pass@5</th>
                <th class="num">Mean Reward</th>
                <th class="num">.cftl</th>
                <th class="num">.cfta</th>
              </tr>
            </thead>
            <tbody>{hl_body}</tbody>
          </table>
        </section>
        """
    else:
        headline_html = ""

    seal_line = (
        f"<div><strong>Crate Seal SHA-256:</strong> <code>{_h(crate_manifest_sha256_placeholder)}</code></div>"
        if crate_manifest_sha256_placeholder
        else '<div><strong>Crate Seal Manifest:</strong> see <a href="crate_manifest.json"><code>crate_manifest.json</code></a></div>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>cft-llm v{_h(crate_version)} — RO-Crate {_h(RO_CRATE_VERSION)} ({_h(crate_profile)})</title>
  <style>
    :root {{
      --bg: #fafafa; --fg: #18181b; --muted: #52525b; --card: #ffffff;
      --border: #e4e4e7; --accent: #1d4ed8; --code-bg: #f4f4f5;
      --pass-bg: #dcfce7; --pass-fg: #166534;
      --warn-bg: #fef9c3; --warn-fg: #854d0e;
      --rev-bg: #ffedd5; --rev-fg: #9a3412;
      --fail-bg: #fee2e2; --fail-fg: #991b1b;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg); color: var(--fg); line-height: 1.55; margin: 0; padding: 2rem 1rem;
    }}
    main {{ max-width: 1080px; margin: 0 auto; }}
    header {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 1.5rem 1.75rem; margin-bottom: 1.5rem;
    }}
    h1 {{ margin: 0 0 0.4rem 0; font-size: 1.65rem; }}
    h2 {{ margin: 1.75rem 0 0.75rem 0; font-size: 1.2rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }}
    h3 {{ margin: 1.25rem 0 0.5rem 0; font-size: 1.0rem; }}
    section {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 1.25rem 1.5rem; margin-bottom: 1.25rem;
    }}
    .meta {{ color: var(--muted); font-size: 0.92rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 0.75rem; margin-top: 0.75rem; }}
    .kv {{ background: var(--code-bg); border-radius: 6px; padding: 0.65rem 0.85rem; font-size: 0.86rem; overflow-wrap: anywhere; }}
    code {{ background: var(--code-bg); padding: 0.12rem 0.32rem; border-radius: 4px; font-size: 0.86em; }}
    pre {{ background: var(--code-bg); padding: 0.85rem 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.84rem; }}
    pre code {{ background: none; padding: 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 0.5rem; }}
    th, td {{ text-align: left; padding: 0.5rem 0.65rem; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: var(--code-bg); font-weight: 600; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .muted {{ color: var(--muted); font-size: 0.85rem; }}
    .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-weight: 600; font-size: 0.76rem; }}
    .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge-rev {{ background: var(--rev-bg); color: var(--rev-fg); }}
    .badge-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
    .badge-muted {{ background: var(--code-bg); color: var(--muted); }}
    .callout {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 1rem 1.15rem; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    ul {{ padding-left: 1.25rem; }}
    li {{ margin: 0.25rem 0; }}
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <span class="badge badge-pass">RO-Crate {_h(RO_CRATE_VERSION)}</span>
      <span class="badge badge-muted">Profile: {_h(crate_profile)}</span>
      <span class="badge badge-muted">Version: {_h(crate_version)}</span>
    </div>
    <h1>cft-llm: What Specialization Buys — Reproducible Research Object Crate</h1>
    <p class="meta">
      <strong>Author:</strong> {_h(author.name)}{orcid_html} ({email_links})<br>
      <strong>Date Published:</strong> {_h(date_published)} ·
      <strong>License:</strong> <a href="https://spdx.org/licenses/MIT">MIT</a> (<code>cft-fp256</code> authority: <a href="https://spdx.org/licenses/Apache-2.0">Apache-2.0</a>) ·
      <strong>Repository:</strong> <a href="{_h(DEFAULT_REPO_URL)}">{_h(DEFAULT_REPO_URL)}</a>
      {doi_html}
    </p>
    <p>
      Controlled specialization experiment testing whether hyper-specializing small language models
      (<code>Qwen3-1.7B</code>, <code>Qwen3-4B</code>) via mechanically verified synthetic SFT, Verifiable GRPO,
      SFT-KL GRPO v2, and STaR on an unseen dual-abstraction formal grammar (<code>.cftl</code> / <code>.cfta</code>
      from pinned <code>cft-fp256</code>) yields verifiable program generation. Zero claims rest on LLM judgement.
    </p>
  </header>

  <section>
    <h2>Cryptographic Fingerprints &amp; Authority Pins</h2>
    <div class="grid">
      <div class="kv"><strong>Immutable Payload SHA-256:</strong><br><code>{_h(payload_sha)}</code></div>
      <div class="kv"><strong>Core Experiment SHA-256 (audit↔full invariant):</strong><br><code>{_h(core_sha)}</code></div>
      <div class="kv"><strong>Payload Size / Files:</strong><br>{_h(payload_manifest['file_count'])} files ({_h(_fmt_bytes(int(payload_manifest['total_bytes'])))})<br>{seal_line}</div>
      <div class="kv"><strong><code>cft-llm</code> Git Commit:</strong><br><code>{_h(cft_llm_commit)}</code></div>
      <div class="kv"><strong>Pinned <code>cft-fp256</code> Authority Commit:</strong><br><code>{_h(cft_fp256_commit)}</code> (lang v1.4)</div>
      <div class="kv"><strong>Paper PDF SHA-256:</strong><br><code>{_h(paper_sha)}</code></div>
      <div class="kv"><strong>Metadata Descriptor:</strong><br><a href="ro-crate-metadata.json"><code>ro-crate-metadata.json</code></a> · <a href="payload_manifest.json"><code>payload_manifest.json</code></a> · <a href="crate_manifest.json"><code>crate_manifest.json</code></a></div>
    </div>
  </section>

  <section>
    <h2>Multi-Model Frontier Adversarial Audits ({len(audits)} Registered)</h2>
    {audit_section_html}
  </section>

  {headline_html}

  <section>
    <h2>Quickstart: Offline Verification &amp; Reproduction (Read-Only Crate)</h2>
    <pre><code>W="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1

# 1. Verify cryptographic manifests, offline RO-Crate 1.2 schema (vendored context), and registered audits
bash validate.sh

# 2. Run authority pin, pytest suite, and all 4 planted-fault negative controls offline
#    (source/cft-fp256 is auto-discovered as a sibling of source/cft-llm)
STATEROOT="$W/verify-runs" bash source/cft-llm/verify/run.sh --budget quick

# 3. Verify frozen 30-task v1 and 90-task v2 benchmarks + 0% training leakage
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes

# 4. Reproduce exact v2_matched SFT/GRPO training splits byte-for-byte
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.data.build_datasets \\
  --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz \\
  --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz \\
  --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \\
  --out-dir "$W/v2_matched_repro"</code></pre>
    <p>See <a href="REPRODUCE.md"><code>REPRODUCE.md</code></a> for full offline and GPU/cloud reproduction instructions.</p>
  </section>

  <section>
    <h2>Primary Crate Contents</h2>
    <ul>
      <li><a href="REPRODUCE.md"><code>REPRODUCE.md</code></a> &amp; <a href="validate.sh"><code>validate.sh</code></a> — End-to-end read-only offline &amp; GPU reproduction guide</li>
      <li><a href="source/cft-llm/docs/cft-llm.pdf"><code>source/cft-llm/docs/cft-llm.pdf</code></a> — Monograph (<em>What specialization buys</em>; see <code>audits/archive/</code> for prior-round audit reports &amp; remediation notes)</li>
      <li><a href="source/cft-llm/README.md"><code>source/cft-llm/README.md</code></a> &amp; <a href="source/cft-llm/docs/LEDGER.md"><code>source/cft-llm/docs/LEDGER.md</code></a> — Project summary &amp; append-only experiment ledger</li>
      <li><a href="source/cft-llm/docs/v2_0_vs_v2_1_delta.json"><code>docs/v2_0_vs_v2_1_delta.json</code></a> &amp; <a href="source/cft-llm/docs/stats_summary.json"><code>docs/stats_summary.json</code></a> — Audited <code>benchmark_v2.1</code> rescoring delta &amp; exact statistical tests</li>
      <li><a href="source/cft-llm/"><code>source/cft-llm/</code></a> &amp; <a href="source/cft-fp256/"><code>source/cft-fp256/</code></a> — Pinned experiment codebase + pinned formal verifier authority</li>
      <li><a href="source/cft-llm/data/README.md"><code>source/cft-llm/data/</code></a> — 4,689 mechanically verified DeepSeek-R1 training programs + frozen split manifests</li>
      <li><a href="artifacts/evals/"><code>artifacts/evals/</code></a> — All 182 H200 <code>benchmark_v2</code> runs (16,380 completions) + all local &amp; frontier transcripts</li>
      <li><a href="artifacts/training_logs/"><code>artifacts/training_logs/</code></a> — Complete local SFT/GRPO/GRPO-v2/STaR logs &amp; H200 orchestration logs</li>
      <li><a href="artifacts/models/SHA256SUMS.txt"><code>artifacts/models/</code></a> — 42 LoRA adapter archives (bundled in <code>full</code> profile; external SHA-256 links in <code>audit</code> profile) &amp; base model revision metadata</li>
      <li><a href="artifacts/verification/verify-run-receipt/"><code>artifacts/verification/verify-run-receipt/</code></a> — Full mechanical verification gate receipt</li>
      <li><a href="environment/requirements-ml-lock.txt"><code>environment/</code></a> — Deduplicated Python ML lockfile, exact per-run training recipes, &amp; GPU/CUDA hardware report</li>
      <li><a href="audits/README.md"><code>audits/</code></a> — Adversarial audit instructions, single-file template, JSON Schema, prior-round archive (<code>audits/archive/</code>), and submitted frontier-model reports</li>
    </ul>
  </section>
</main>
</body>
</html>
"""
