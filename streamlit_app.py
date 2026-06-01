import math
import re
from html import escape
from html.parser import HTMLParser
from typing import Any

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Primer-BLAST Inspector", layout="wide")

st.markdown(
    """
    <style>
      .mono-table table {
        width: 100%;
        border-collapse: collapse;
      }
      .mono-table th, .mono-table td {
        border: 1px solid #d9d9d9;
        padding: 6px 8px;
        vertical-align: top;
      }
      .mono-table td.mono {
        font-family: Consolas, Menlo, Monaco, monospace;
        white-space: pre-wrap;
        font-size: 0.9rem;
        line-height: 1.15rem;
      }
      .metric-card {
        background: #f7f8fa;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
        color: #111827;
      }
      .small-note {
        color: #555;
        font-size: 0.9rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.replace("\xa0", " ")).strip()


class HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        elif tag in {"br", "p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def get_text(self) -> str:
        return "".join(self.parts)


@st.cache_data(show_spinner=False)
def fetch_primer_blast_text(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (PrimerBlastInspector/1.0)",
    }
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    parser = HTMLTextExtractor()
    parser.feed(response.text)
    text = parser.get_text()
    lines = [normalize_line(x) for x in text.splitlines()]
    return "\n".join([x for x in lines if x])


def split_primer_pair_sections(text: str) -> list[tuple[int, str]]:
    pattern = list(re.finditer(r"(?m)^Primer pair (\d+)\s*$", text))
    sections: list[tuple[int, str]] = []
    for idx, match in enumerate(pattern):
        pair_no = int(match.group(1))
        start = match.start()
        end = pattern[idx + 1].start() if idx + 1 < len(pattern) else len(text)
        sections.append((pair_no, text[start:end]))
    return sections


def extract_first_intended_product_length(section: str) -> int | None:
    intended_idx = section.find("Products on intended targets")
    if intended_idx == -1:
        return None
    next_idx = section.find("Products on potentially unintended templates", intended_idx)
    target_block = section[intended_idx: next_idx if next_idx != -1 else len(section)]
    match = re.search(r"product length = (\d+)", target_block)
    return int(match.group(1)) if match else None


def extract_pair_primers(section: str) -> tuple[str | None, str | None]:
    intended_idx = section.find("Products on intended targets")
    header_block = section[: intended_idx if intended_idx != -1 else len(section)]

    forward = None
    reverse = None

    forward_patterns = [
        r"Forward primer\s*([A-Z]{15,30})\s*(?:Plus|Minus)",
        r"Forward primer\s+\d+\s+([A-Z]{15,30})\s+\d+",
    ]
    reverse_patterns = [
        r"Reverse primer\s*([A-Z]{15,30})\s*(?:Plus|Minus)",
        r"Reverse primer\s+\d+\s+([A-Z]{15,30})\s+\d+",
    ]

    for pattern in forward_patterns:
        match = re.search(pattern, header_block)
        if match:
            forward = match.group(1)
            break

    for pattern in reverse_patterns:
        match = re.search(pattern, header_block)
        if match:
            reverse = match.group(1)
            break

    if forward and reverse:
        return forward, reverse

    lines = [normalize_line(x) for x in section.splitlines() if normalize_line(x)]
    for line in lines:
        if forward is None:
            match = re.match(r"^Forward primer\s+\d+\s+([A-Z]{15,30})\s+\d+$", line)
            if match:
                forward = match.group(1)
        if reverse is None:
            match = re.match(r"^Reverse primer\s+\d+\s+([A-Z]{15,30})\s+\d+$", line)
            if match:
                reverse = match.group(1)
        if forward and reverse:
            break

    return forward, reverse


def format_compact_primer_block(pair_no: int, forward: str | None, reverse: str | None) -> str:
    lines = []
    if forward:
        lines.append(f"primer-{pair_no}F\t{forward}")
    if reverse:
        lines.append(f"primer-{pair_no}R\t{reverse}")
    return "\n".join(lines)


def parse_alignment_features(alignment: str) -> dict[str, Any]:
    aln = alignment.strip()
    dots_total = aln.count(".")
    run3 = 0
    mm_pos3 = None
    for idx, ch in enumerate(reversed(aln), start=1):
        if ch == ".":
            run3 += 1
        else:
            mm_pos3 = idx
            break
    if mm_pos3 is None:
        mm_pos3 = len(aln) + 1
    return {
        "dots_total": dots_total,
        "run3": run3,
        "mm_pos3": mm_pos3,
    }


def per_primer_score(alignment: str, total_dot_weight: float, terminal_discount: float) -> float:
    feats = parse_alignment_features(alignment)
    run3 = feats["run3"]
    dots_total = feats["dots_total"]
    mm_pos3 = feats["mm_pos3"]

    run_score_map = {
        0: 0,
        1: 0,
        2: 1,
        3: 3,
        4: 6,
        5: 10,
        6: 15,
        7: 21,
    }
    run_score = run_score_map.get(run3, 28)

    dot_bonus = max(0, dots_total - 7) * total_dot_weight

    if mm_pos3 == 1:
        discount = terminal_discount
    elif mm_pos3 == 2:
        discount = terminal_discount * 0.5
    elif mm_pos3 == 3:
        discount = terminal_discount * 0.25
    else:
        discount = 0

    score = max(0.0, run_score + dot_bonus - discount)
    return round(score, 2)


def size_factor(product_length: int, lt500: float, lt1000: float, lt1500: float, lt2500: float, gte2500: float) -> float:
    if product_length < 500:
        return lt500
    if product_length < 1000:
        return lt1000
    if product_length < 1500:
        return lt1500
    if product_length < 2500:
        return lt2500
    return gte2500


def pairing_mode_and_scores(hits: list[dict[str, Any]]) -> tuple[str, list[float], list[dict[str, Any]], list[dict[str, Any]]]:
    fwd = [h for h in hits if h["primer_type"] == "Forward"]
    rev = [h for h in hits if h["primer_type"] == "Reverse"]

    fwd_sorted = sorted(fwd, key=lambda x: x["bind_score"], reverse=True)
    rev_sorted = sorted(rev, key=lambda x: x["bind_score"], reverse=True)

    if fwd_sorted and rev_sorted:
        return "Fwd+Rev", [fwd_sorted[0]["bind_score"], rev_sorted[0]["bind_score"]], fwd_sorted, rev_sorted
    if len(fwd_sorted) >= 2:
        return "Fwd+Fwd", [fwd_sorted[0]["bind_score"], fwd_sorted[1]["bind_score"]], fwd_sorted, rev_sorted
    if len(rev_sorted) >= 2:
        return "Rev+Rev", [rev_sorted[0]["bind_score"], rev_sorted[1]["bind_score"]], fwd_sorted, rev_sorted
    if fwd_sorted:
        return "Single-sided Fwd", [fwd_sorted[0]["bind_score"]], fwd_sorted, rev_sorted
    if rev_sorted:
        return "Single-sided Rev", [rev_sorted[0]["bind_score"]], fwd_sorted, rev_sorted
    return "Unclear", [0.0], fwd_sorted, rev_sorted


def pairing_factor(mode: str, canonical_factor: float, same_factor: float, single_factor: float) -> float:
    if mode == "Fwd+Rev":
        return canonical_factor
    if mode in {"Fwd+Fwd", "Rev+Rev"}:
        return same_factor
    return single_factor


def risk_label(score: float, product_length: int) -> str:
    if product_length < 500 and score >= 12:
        return "high"
    if score >= 20:
        return "high"
    if score >= 8:
        return "moderate"
    return "low"


def parse_offtargets(section: str, total_dot_weight: float, terminal_discount: float, canonical_factor: float, same_factor: float, single_factor: float, lt500: float, lt1000: float, lt1500: float, lt2500: float, gte2500: float) -> list[dict[str, Any]]:
    marker = "Products on potentially unintended templates"
    start = section.find(marker)
    if start == -1:
        return []
    block = section[start + len(marker):]
    end_markers = ["Products on target templates", "If you want to allow any of the unintended targets"]
    ends = [block.find(m) for m in end_markers if block.find(m) != -1]
    if ends:
        block = block[: min(ends)]

    lines = [normalize_line(x) for x in block.splitlines() if normalize_line(x)]
    offtargets: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending_primer: dict[str, Any] | None = None

    primer_re = re.compile(r"^(Forward primer|Reverse primer)\s+\d+\s+([A-Z]+)\s+\d+$")
    template_re = re.compile(r"^Template\s+\d+\s+([A-Z.\-]+)(?:\s+\d+)?$")

    for line in lines:
        if line.startswith(">"):
            if current is not None:
                current.setdefault("targets", []).append(line)
            continue

        m_prod = re.match(r"^product length = (\d+)$", line)
        if m_prod:
            if current is not None:
                offtargets.append(current)
            current = {
                "product_length": int(m_prod.group(1)),
                "hits": [],
                "targets": [],
            }
            pending_primer = None
            continue

        if current is None:
            continue

        m_primer = primer_re.match(line)
        if m_primer:
            pending_primer = {
                "primer_type": "Forward" if m_primer.group(1).startswith("Forward") else "Reverse",
                "sequence": m_primer.group(2),
            }
            continue

        m_template = template_re.match(line)
        if m_template and pending_primer is not None:
            alignment = m_template.group(1)
            hit = {
                **pending_primer,
                "alignment": alignment,
            }
            hit.update(parse_alignment_features(alignment))
            hit["bind_score"] = per_primer_score(alignment, total_dot_weight, terminal_discount)
            current["hits"].append(hit)
            pending_primer = None
            continue

    if current is not None:
        offtargets.append(current)

    for ot in offtargets:
        mode, component_scores, fwd_hits, rev_hits = pairing_mode_and_scores(ot["hits"])
        ot["pairing_mode"] = mode
        ot["component_scores"] = component_scores
        ot["fwd_hits"] = fwd_hits
        ot["rev_hits"] = rev_hits
        ot["pairing_factor"] = pairing_factor(mode, canonical_factor, same_factor, single_factor)
        ot["size_factor"] = size_factor(ot["product_length"], lt500, lt1000, lt1500, lt2500, gte2500)
        ot["score"] = round(sum(component_scores) * ot["pairing_factor"] * ot["size_factor"], 2)
        ot["risk"] = risk_label(ot["score"], ot["product_length"])
    return offtargets


def parse_pairs(text: str, scoring: dict[str, float]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for pair_no, section in split_primer_pair_sections(text):
        intended_len = extract_first_intended_product_length(section)
        forward_primer, reverse_primer = extract_pair_primers(section)
        offtargets = parse_offtargets(
            section,
            total_dot_weight=scoring["total_dot_weight"],
            terminal_discount=scoring["terminal_discount"],
            canonical_factor=scoring["canonical_factor"],
            same_factor=scoring["same_factor"],
            single_factor=scoring["single_factor"],
            lt500=scoring["size_lt500"],
            lt1000=scoring["size_lt1000"],
            lt1500=scoring["size_lt1500"],
            lt2500=scoring["size_lt2500"],
            gte2500=scoring["size_gte2500"],
        )
        count_penalty = scoring["count_weight"] * len(offtargets)
        total_penalty = round(sum(x["score"] for x in offtargets) + count_penalty, 2)
        pairs.append(
            {
                "pair_no": pair_no,
                "intended_product_length": intended_len,
                "forward_primer": forward_primer,
                "reverse_primer": reverse_primer,
                "primer_block": format_compact_primer_block(pair_no, forward_primer, reverse_primer),
                "offtargets": offtargets,
                "offtarget_count": len(offtargets),
                "short_offtargets_lt500": sum(1 for x in offtargets if x["product_length"] < 500),
                "short_offtargets_lt1000": sum(1 for x in offtargets if x["product_length"] < 1000),
                "worst_offtarget": max((x["score"] for x in offtargets), default=0),
                "total_penalty": total_penalty,
            }
        )
    return sorted(pairs, key=lambda x: (x["total_penalty"], x["offtarget_count"], x["pair_no"]))


def off_target_rows_for_table(offtargets: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for ot in offtargets:
        rows.append(
            {
                "product_length": ot["product_length"],
                "pairing": ot["pairing_mode"],
                "score": ot["score"],
                "risk": ot["risk"],
                "size_factor": ot["size_factor"],
                "pairing_factor": ot["pairing_factor"],
                "component_scores": ", ".join(str(x) for x in ot["component_scores"]),
            }
        )
    return pd.DataFrame(rows)


def hits_to_text(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for h in hits:
        blocks.append(f"{h['sequence']}\n{h['alignment']}\nrun3={h['run3']} dots={h['dots_total']} first_mm_from_3p={h['mm_pos3']} bind={h['bind_score']}")
    return "\n\n".join(blocks)


def render_alignment_table(offtargets: list[dict[str, Any]]) -> None:
    html = [
        '<div class="mono-table"><table>',
        '<thead><tr><th>product length</th><th>Fwd</th><th>Rev</th></tr></thead><tbody>',
    ]
    for ot in offtargets:
        fwd_text = hits_to_text(ot["fwd_hits"]) if ot["fwd_hits"] else ""
        rev_text = hits_to_text(ot["rev_hits"]) if ot["rev_hits"] else ""
        html.append(
            "<tr>"
            f"<td>{ot['product_length']}<br><span class='small-note'>{escape(ot['pairing_mode'])} · score={ot['score']} · {escape(ot['risk'])}</span></td>"
            f"<td class='mono'>{escape(fwd_text)}</td>"
            f"<td class='mono'>{escape(rev_text)}</td>"
            "</tr>"
        )
    html.append("</tbody></table></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


st.title("NCBI Primer-BLAST quick inspector")
st.markdown(
    """
This app loads a Primer-BLAST result URL, ranks primer pairs by **off-target occurrence risk**, and shows the non-specific amplicons in a **3-column monospace view**.

Current defaults reflect your discussion:
- **<500 bp off-targets** are weighted as **high risk**
- **500–999 bp** off-targets are still concerning
- **~1 kb same-primer products** can stay **low-to-moderate** unless other factors are strong
- **3' contiguous perfect match** matters more than central matching
- a **terminal 3' mismatch** gets a strong discount, but not absolute zero risk
    """
)

with st.sidebar:
    st.header("Scoring controls")
    total_dot_weight = st.slider("Weight per dot above 7 total matches", 0.0, 2.0, 0.5, 0.1)
    terminal_discount = st.slider("Discount for terminal 3' mismatch", 0.0, 12.0, 8.0, 0.5)
    count_weight = st.slider("Penalty per unintended product", 0.0, 5.0, 1.5, 0.1)

    st.subheader("Pairing factors")
    canonical_factor = st.slider("Fwd+Rev factor", 0.1, 2.0, 1.0, 0.05)
    same_factor = st.slider("Fwd+Fwd / Rev+Rev factor", 0.05, 1.5, 0.35, 0.05)
    single_factor = st.slider("Single-sided factor", 0.05, 1.0, 0.2, 0.05)

    st.subheader("Product-size factors")
    size_lt500 = st.slider("<500 bp", 0.1, 4.0, 2.5, 0.1)
    size_lt1000 = st.slider("500–999 bp", 0.1, 3.0, 1.3, 0.1)
    size_lt1500 = st.slider("1000–1499 bp", 0.05, 2.0, 0.35, 0.05)
    size_lt2500 = st.slider("1500–2499 bp", 0.05, 1.5, 0.2, 0.05)
    size_gte2500 = st.slider(">=2500 bp", 0.01, 1.0, 0.1, 0.01)

    st.markdown(
        """
<div class="metric-card">
<b>Interpretation note</b><br>
The total score is intended for <b>triage</b>, not absolute truth. A same-primer ~1 kb product with long 3' support is allowed to remain lower risk than a short canonical off-target.
</div>
        """,
        unsafe_allow_html=True,
    )

scoring = {
    "total_dot_weight": total_dot_weight,
    "terminal_discount": terminal_discount,
    "count_weight": count_weight,
    "canonical_factor": canonical_factor,
    "same_factor": same_factor,
    "single_factor": single_factor,
    "size_lt500": size_lt500,
    "size_lt1000": size_lt1000,
    "size_lt1500": size_lt1500,
    "size_lt2500": size_lt2500,
    "size_gte2500": size_gte2500,
}

default_url = "https://www.ncbi.nlm.nih.gov/tools/primer-blast/primertool.cgi?ctg_time=1779895551&job_key=_fciDpWwmBi_JoIjj0OmEfVYtyPYS6w-2Q"
url = st.text_input("Primer-BLAST result URL", value=default_url)

load = st.button("Load and score", type="primary")

if load:
    try:
        with st.spinner("Fetching and parsing Primer-BLAST result..."):
            text = fetch_primer_blast_text(url)
            pairs = parse_pairs(text, scoring)

        if not pairs:
            st.error("No primer-pair sections were parsed from this page.")
            st.stop()

        summary_df = pd.DataFrame(
            [
                {
                    "rank": idx + 1,
                    "primer_pair": p["pair_no"],
                    "target_bp": p["intended_product_length"],
                    "total_penalty": p["total_penalty"],
                    "offtargets": p["offtarget_count"],
                    "offtargets_<500": p["short_offtargets_lt500"],
                    "offtargets_<1000": p["short_offtargets_lt1000"],
                    "worst_offtarget": p["worst_offtarget"],
                }
                for idx, p in enumerate(pairs)
            ]
        )

        st.subheader("Ranked primer pairs")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.subheader("Primer-pair breakdown")
        for idx, pair in enumerate(pairs):
            title = (
                f"Rank {idx + 1} · Primer pair {pair['pair_no']} · target {pair['intended_product_length']} bp "
                f"· penalty {pair['total_penalty']}"
            )
            with st.expander(title, expanded=(idx == 0)):
                cols = st.columns(4)
                cols[0].metric("Total penalty", pair["total_penalty"])
                cols[1].metric("Off-targets", pair["offtarget_count"])
                cols[2].metric("<500 bp", pair["short_offtargets_lt500"])
                cols[3].metric("Worst hit", pair["worst_offtarget"])

                if pair["primer_block"]:
                    st.markdown("**Primer sequences**")
                    st.code(pair["primer_block"], language=None)

                if pair["offtargets"]:
                    st.markdown("**Off-target score breakdown**")
                    st.dataframe(off_target_rows_for_table(pair["offtargets"]), use_container_width=True, hide_index=True)
                    st.markdown("**Non-specific amplicons**")
                    render_alignment_table(pair["offtargets"])
                else:
                    st.success("No unintended products parsed for this primer pair.")

        with st.expander("Parsed text preview"):
            st.text(text[:8000])

    except requests.HTTPError as exc:
        st.error(f"HTTP error while fetching URL: {exc}")
    except requests.RequestException as exc:
        st.error(f"Network error while fetching URL: {exc}")
    except Exception as exc:
        st.exception(exc)
