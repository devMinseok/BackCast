"""Human-in-the-loop local workspace artifact persistence (Markdown, YAML, JSONL, JSON)."""

from __future__ import annotations

from pathlib import Path

import yaml

from backcast.models import (
    ChannelScorecard,
    ChecklistItem,
    DatedClaim,
    PersonaProfile,
    TriageDecision,
    VideoCandidate,
)


class WorkspaceManager:
    """Reads and writes editable creator artifacts under workspace/channels/<slug>/."""

    def __init__(self, workspace_root: Path) -> None:
        self.root = workspace_root
        self.root.mkdir(parents=True, exist_ok=True)

    def channel_dir(self, slug: str) -> Path:
        path = self.root / "channels" / slug
        path.mkdir(parents=True, exist_ok=True)
        return path

    # --- Persona & Editable Playbook / Checklist ---

    def save_persona(self, persona: PersonaProfile) -> dict[str, Path]:
        cdir = self.channel_dir(persona.channel_slug)
        persona_path = cdir / "persona.yaml"
        checklist_path = cdir / "checklist.yaml"
        playbook_path = cdir / "playbook.md"

        persona_data = persona.model_dump(mode="json")
        persona_path.write_text(
            yaml.safe_dump(persona_data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        checklist_data = [item.model_dump(mode="json") for item in persona.checklist]
        checklist_path.write_text(
            yaml.safe_dump(checklist_data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        playbook_path.write_text(render_playbook_markdown(persona), encoding="utf-8")

        return {
            "persona": persona_path,
            "checklist": checklist_path,
            "playbook": playbook_path,
        }

    def load_persona(self, slug: str) -> PersonaProfile:
        cdir = self.channel_dir(slug)
        persona_path = cdir / "persona.yaml"
        if not persona_path.exists():
            raise FileNotFoundError(
                f"Persona not found for '{slug}' at {persona_path}. Run `backcast distill {slug}` first."
            )
        raw = yaml.safe_load(persona_path.read_text(encoding="utf-8"))
        persona = PersonaProfile.model_validate(raw)

        # Allow human edits to checklist.yaml to override persona.yaml cleanly.
        checklist_path = cdir / "checklist.yaml"
        if checklist_path.exists():
            cl_raw = yaml.safe_load(checklist_path.read_text(encoding="utf-8"))
            if isinstance(cl_raw, list):
                persona.checklist = [ChecklistItem.model_validate(item) for item in cl_raw]
        return persona

    # --- Dated Claims (JSONL) ---

    def save_claims(self, slug: str, claims: list[DatedClaim]) -> Path:
        path = self.channel_dir(slug) / "claims.jsonl"
        lines = [claim.model_dump_json() for claim in claims]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path

    def load_claims(self, slug: str) -> list[DatedClaim]:
        path = self.channel_dir(slug) / "claims.jsonl"
        if not path.exists():
            return []
        claims: list[DatedClaim] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                claims.append(DatedClaim.model_validate_json(stripped))
        return claims

    # --- Verification Scorecard ---

    def save_scorecard(self, scorecard: ChannelScorecard) -> Path:
        path = self.channel_dir(scorecard.channel_slug) / "scorecard.json"
        path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_scorecard(self, slug: str) -> ChannelScorecard | None:
        path = self.channel_dir(slug) / "scorecard.json"
        if not path.exists():
            return None
        return ChannelScorecard.model_validate_json(path.read_text(encoding="utf-8"))

    # --- HTML Report ---

    def report_path(self, slug: str) -> Path:
        return self.channel_dir(slug) / "report.html"

    # --- AI Triage Audit Log (YAML) ---

    def save_triage(
        self,
        slug: str,
        candidates: list[VideoCandidate],
        decisions: list[TriageDecision],
    ) -> Path:
        path = self.channel_dir(slug) / "triage.yaml"
        cand_map = {c.video_id: c for c in candidates}
        rows = []
        for d in decisions:
            c = cand_map.get(d.video_id)
            rows.append(
                {
                    "video_id": d.video_id,
                    "title": c.title if c else "",
                    "published_at": c.published_at.isoformat() if c and c.published_at else None,
                    "duration_sec": c.duration_sec if c else 0,
                    "url": c.url if c else f"https://www.youtube.com/watch?v={d.video_id}",
                    "decision": d.decision,
                    "category": d.category,
                    "relevance_score": round(d.relevance_score, 3),
                    "reason": d.reason,
                }
            )
        path.write_text(
            yaml.safe_dump(rows, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path

    def load_triage_kept_candidates(self, slug: str) -> list[VideoCandidate]:
        """Load kept VideoCandidates from human-inspectable triage.yaml."""
        path = self.channel_dir(slug) / "triage.yaml"
        if not path.exists():
            raise FileNotFoundError(
                f"Triage file not found for '{slug}' at {path}. Run `backcast triage` first."
            )
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        from datetime import date

        kept: list[VideoCandidate] = []
        for row in raw:
            if not isinstance(row, dict) or row.get("decision") != "keep":
                continue
            pub_raw = row.get("published_at")
            pub_date = date.fromisoformat(str(pub_raw)) if pub_raw else None
            vid = str(row["video_id"])
            kept.append(
                VideoCandidate(
                    video_id=vid,
                    title=str(row.get("title") or vid),
                    url=str(row.get("url") or f"https://www.youtube.com/watch?v={vid}"),
                    published_at=pub_date,
                    duration_sec=int(row.get("duration_sec") or 0),
                )
            )
        return kept


def render_playbook_markdown(persona: PersonaProfile) -> str:
    """Render a clean, human-readable Markdown playbook with clickable video citations."""
    lines: list[str] = [
        f"# {persona.display_name} — Investment Playbook",
        "",
        f"- **Channel Slug**: `{persona.channel_slug}`",
        f"- **Investment Style**: {persona.investment_style}",
        f"- **Source Videos Distilled**: {persona.source_video_count}",
        f"- **Updated At**: {persona.updated_at.strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Core Philosophy",
        "",
        persona.core_philosophy,
        "",
    ]

    if persona.tone_notes:
        lines.extend(["## Analytical Style & Tone", "", persona.tone_notes, ""])

    if persona.known_biases:
        lines.append("## Observed Biases & Watchouts")
        lines.append("")
        for bias in persona.known_biases:
            lines.append(f"- {bias}")
        lines.append("")

    lines.append("## Core Mental Models & Heuristics")
    lines.append("")
    if not persona.heuristics:
        lines.append("_No heuristics extracted yet._")
    for h in persona.heuristics:
        cite_links = ", ".join(
            f"[{c.video_id}@{int(c.timestamp_sec)}s]({c.youtube_url})" for c in h.citations
        )
        lines.extend(
            [
                f"### [{h.id}] {h.rule} (`{h.category}`)",
                f"- **When**: {h.condition}",
                f"- **Action**: {h.action}",
                f"- **Rationale**: {h.rationale}",
                f"- **Sources**: {cite_links}",
                "",
            ]
        )

    lines.append("## Stock Evaluation Checklist")
    lines.append("")
    lines.append("| ID | Category | Weight | Criterion | Bullish Signal | Red Flag |")
    lines.append("|---|---|---:|---|---|---|")
    for item in persona.checklist:
        lines.append(
            f"| `{item.id}` | {item.category} | {item.weight:.1f} | "
            f"{item.criterion} | {item.bullish_signal} | {item.red_flag} |"
        )
    lines.append("")
    lines.append(
        "> _Generated by BackCast. Edit `checklist.yaml` or `persona.yaml` directly to refine your persona._"
    )
    return "\n".join(lines) + "\n"
