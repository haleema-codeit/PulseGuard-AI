"""Landing-page and workspace-navigation views for PulseGuard AI."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st


_RESEARCH_URL = (
    "https://www.sciencedirect.com/science/article/pii/S2665910726000617"
)
_PORTRAIT_PATH = Path(__file__).resolve().parent.parent / "assets/images/pulseguard-portrait.jpg"
_WORKSPACE_BANNER_PATH = (
    Path(__file__).resolve().parent.parent / "assets/images/pulseguard-workspace-banner.png"
)


@st.cache_data(show_spinner=False)
def _asset_data_uri(path: str, media_type: str, modified_ns: int) -> str:
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _portrait_data_uri() -> str:
    return _asset_data_uri(
        str(_PORTRAIT_PATH), "image/jpeg", _PORTRAIT_PATH.stat().st_mtime_ns
    )


def _workspace_banner_data_uri() -> str:
    return _asset_data_uri(
        str(_WORKSPACE_BANNER_PATH),
        "image/png",
        _WORKSPACE_BANNER_PATH.stat().st_mtime_ns,
    )


_PAGE_STYLES = """
<style>
:root {
  --pg-paper: #F4F1EA;
  --pg-ink: #1B1A17;
  --pg-green: #1F6F5B;
  --pg-red: #D6381F;
  --pg-amber: #B8892B;
  --pg-teal: #102E2C;
  --pg-line: #D5CCBD;
}
.block-container { max-width: 1540px; padding-top: 1rem; }
.stApp { background: var(--pg-paper); color: var(--pg-ink); }
.pg-nav-wrap { border-bottom: 1px solid var(--pg-line); margin-bottom: 1.25rem; }
.pg-nav-brand { display:flex; align-items:center; gap:11px; min-height:46px; }
.pg-nav-brand svg { width:34px; height:40px; flex:none; }
.pg-nav-brand strong { font:700 18px/1 Georgia,serif; letter-spacing:-.02em; }
.pg-nav-brand strong span, .pg-hero-title .brand-ai, .pg-workspace-title span { color:var(--pg-green); }
.pg-nav-tagline { color:#6f6a60; font:italic 13px Georgia,serif; text-align:right; padding-top:12px; }
.st-key-pg_navigation [data-testid="stButton"] button {
  min-height:40px; border:0; border-radius:0; background:transparent;
  color:#292722; font-size:13px; font-weight:600; padding:.45rem .25rem;
  border-bottom:2px solid transparent;
}
.st-key-pg_navigation [data-testid="stButton"] button:hover {
  color:var(--pg-green); border-color:var(--pg-green); background:transparent;
}
.st-key-pg_navigation [data-testid="stButton"] button:disabled {
  color:var(--pg-green); opacity:1; border-color:var(--pg-green);
}
.pg-nav-anchor {
  display:block; text-align:center; text-decoration:none !important;
  color:#292722 !important; font-size:13px; font-weight:600;
  padding:12px 3px 10px; border-bottom:2px solid transparent;
}
.pg-nav-anchor:hover { color:var(--pg-green) !important; border-color:var(--pg-green); }
.st-key-pg_overview_hero {
  position:relative; isolation:isolate; overflow:hidden;
  margin:8px 0 0; border:1px solid #D2C7B6; border-radius:18px;
  background:linear-gradient(90deg,#F4F1EA 0%,#F4F1EA 43%,#E9E1D2 53%,#153B35 70%,#102F2A 100%);
  box-shadow:0 12px 30px rgba(31,26,17,.06);
}
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] { gap:0 !important; align-items:stretch; }
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
  padding:0 !important; display:flex; flex-direction:column;
}
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlockBorderWrapper"],
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlockBorderWrapper"] > div,
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"],
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stElementContainer"],
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stMarkdown"],
.st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stMarkdownContainer"] {
  height:100%; flex:1 1 auto;
}
.st-key-pg_hero_copy_wrap {
  min-height:488px; height:100%; display:flex; flex-direction:column; justify-content:center;
  gap:24px !important; padding:42px 28px 36px 46px; box-sizing:border-box;
}
.st-key-pg_hero_copy_wrap [data-testid="stElementContainer"],
.st-key-pg_hero_copy_wrap [data-testid="stMarkdown"],
.st-key-pg_hero_copy_wrap [data-testid="stMarkdownContainer"] {
  width:100% !important; max-width:100% !important; box-sizing:border-box !important;
}
.pg-hero-copy {
  min-height:0; display:flex; flex-direction:column; justify-content:center;
  padding:0; background:transparent; border:0;
}
.pg-eyebrow {
  display:inline-block; width:max-content; max-width:100%;
  color:#615647; background:#E9DFCE; border-radius:999px;
  padding:6px 12px; font:700 10px/1.2 system-ui,sans-serif;
  letter-spacing:.18em; text-transform:uppercase;
}
.stApp .pg-hero-title {
  display:flex; gap:.16em; white-space:nowrap;
  margin:16px 0 4px; color:var(--pg-ink);
  font:800 clamp(42px,4.8vw,68px)/.98 Georgia,"Times New Roman",serif;
  letter-spacing:-.06em;
}
.pg-hero-title .brand-word { color:var(--pg-ink); }
.pg-hero-title .brand-ai { color:var(--pg-green); }
.stApp .pg-hero-question {
  margin:8px 0 14px; color:#24211c;
  font:italic 600 clamp(23px,2.55vw,36px)/1.08 Georgia,serif;
}
.pg-hero-copy p { max-width:600px; margin:0; color:#514b42; font:16px/1.5 Georgia,serif; }
.pg-hero-rule { width:64px; height:2px; margin:0 0 14px; background:var(--pg-red); }
.pg-hero-art {
  min-height:488px; height:100%; overflow:hidden; position:relative;
  background:#102F2A; border:0; color:#F4F1EA;
}
.pg-portrait {
  position:absolute; inset:0; background-image:var(--pg-portrait);
  background-size:auto 100%; background-position:35% center; background-repeat:no-repeat;
  filter:saturate(.84) contrast(1.03);
  -webkit-mask-image:radial-gradient(ellipse 82% 82% at 56% 48%,#000 60%,transparent 100%);
  mask-image:radial-gradient(ellipse 82% 82% at 56% 48%,#000 60%,transparent 100%);
}
.pg-hero-art::before {
  content:""; position:absolute; z-index:2; inset:0; pointer-events:none;
  background:
    linear-gradient(90deg,#F4F1EA 0%,rgba(244,241,234,.62) 7%,rgba(244,241,234,.12) 20%,transparent 34%,rgba(16,47,42,.10) 74%,rgba(16,47,42,.48) 100%),
    linear-gradient(0deg,rgba(16,47,42,.78) 0%,rgba(16,47,42,.18) 15%,transparent 34%,rgba(16,47,42,.04) 100%);
}
.pg-wave-lines { position:absolute; z-index:3; left:0; right:0; bottom:0; width:100%; height:82px; opacity:.58; pointer-events:none; }
.pg-wave-lines path { fill:none; stroke:rgba(151,205,172,.72); stroke-width:1.2; }
.pg-art-label {
  position:absolute; z-index:4; right:22px; top:18px; color:#E7E1D2;
  font:italic 14px Georgia,serif; letter-spacing:.03em;
}
.pg-frame-previews {
  position:absolute; z-index:4; top:56px; right:clamp(75px,13vw,190px);
  display:flex; align-items:flex-start; gap:5px;
}
.pg-frame-thumb {
  width:clamp(30px,3.6vw,42px); height:clamp(40px,4.7vw,54px);
  display:block; border:1px solid rgba(226,234,217,.72);
  border-radius:5px; background-image:linear-gradient(rgba(16,47,42,.08),rgba(16,47,42,.2)),var(--pg-portrait);
  background-size:cover; box-shadow:0 4px 12px rgba(0,0,0,.2);
}
.pg-frame-thumb:nth-child(1) { background-position:43% 42%; }
.pg-frame-thumb:nth-child(2) { background-position:54% 39%; }
.pg-frame-thumb:nth-child(3) { background-position:61% 45%; }
.pg-art-card {
  position:absolute; z-index:4; right:18px; width:145px; padding:9px 11px;
  color:#F8F3E9; background:rgba(15,35,33,.88);
  border:1px solid rgba(147,196,177,.55); border-radius:9px;
  font:600 12px/1.3 system-ui,sans-serif;
}
.pg-art-card span { display:block; margin-top:3px; color:#B8C6B9; font-size:10px; font-weight:400; }
.pg-art-card.visual { top:56px; width:130px; }
.pg-art-card.signal { right:18px; bottom:126px; width:145px; }
.pg-art-card.review { right:18px; bottom:38px; width:145px; }
.pg-art-card.signal svg { display:block; width:100%; height:30px; margin:5px 0 1px; }
.pg-art-card.signal path { fill:none; stroke:#91D0B5; stroke-width:1.7; stroke-linecap:round; stroke-linejoin:round; }
.pg-art-caption {
  position:absolute; z-index:4; left:18px; bottom:12px;
  color:#D5DDCF; font:8px/1.3 system-ui,sans-serif; letter-spacing:.08em;
}
.st-key-pg_hero_cta_row { width:100% !important; max-width:100% !important; }
.st-key-pg_hero_cta_row [data-testid="stHorizontalBlock"] {
  gap:12px !important; align-items:center !important; justify-content:flex-start !important;
  flex-wrap:wrap !important; width:100% !important;
}
.st-key-pg_hero_cta_row [data-testid="stColumn"] {
  flex:0 0 auto !important; width:auto !important; min-width:0 !important; padding:0 !important;
}
.st-key-pg_hero_cta_row [data-testid="stElementContainer"],
.st-key-pg_hero_cta_row [data-testid="stMarkdown"],
.st-key-pg_hero_cta_row [data-testid="stMarkdownContainer"],
.st-key-pg_hero_cta_row [data-testid="stButton"] {
  width:auto !important;
}
.pg-cta-row { margin:16px 0 0; align-items:center; }
.pg-cta-link {
  display:inline-flex; align-items:center; justify-content:center; gap:10px;
  min-height:44px; padding:0 22px; border-radius:999px; white-space:nowrap;
  color:#fff !important; background:var(--pg-green);
  text-decoration:none !important; font:650 13px system-ui,sans-serif;
  transition:transform .18s ease, box-shadow .18s ease;
}
.pg-cta-link:hover { transform:translateY(-2px); box-shadow:0 8px 18px #1f6f5b2b; }
.pg-cta-link.secondary { color:var(--pg-ink) !important; background:transparent; border:1px solid #A79D8D; }
.st-key-overview_start_analysis [data-testid="stButton"] button,
.st-key-overview_bottom_analysis [data-testid="stButton"] button {
  min-height:44px; border-radius:999px; padding:0 22px; white-space:nowrap;
  background:var(--pg-red); border-color:var(--pg-red);
  color:#fff; font-weight:700;
}
.st-key-overview_start_analysis [data-testid="stButton"] button:hover,
.st-key-overview_bottom_analysis [data-testid="stButton"] button:hover {
  background:#B8321B; border-color:#B8321B; color:#fff;
}
.pg-proof-strip {
  display:grid; grid-template-columns:1.15fr 1.15fr 1fr;
  margin:14px 0 64px; padding:20px 10px; border:1px solid #DED4C4;
  border-radius:14px; background:rgba(250,247,239,.82);
}
.pg-proof-item { padding:2px 22px; border-right:1px solid #D5CCBD; }
.pg-proof-item:last-child { border-right:0; }
.pg-proof-kicker { color:#817462; font:700 9px system-ui,sans-serif; letter-spacing:.16em; text-transform:uppercase; }
.pg-proof-item h3 { margin:7px 0 5px; font:700 17px Georgia,serif; color:var(--pg-ink); }
.pg-proof-item p { margin:0; color:#625b50; font-size:12px; line-height:1.45; }
.pg-section { margin:0 auto 72px; scroll-margin-top:24px; }
.pg-section-head { max-width:760px; margin:0 0 24px; }
.pg-section-kicker { color:var(--pg-green); font:700 10px system-ui,sans-serif; letter-spacing:.2em; text-transform:uppercase; }
.pg-section h2 { margin:8px 0 10px; color:var(--pg-ink); font:750 clamp(32px,4vw,48px)/1.04 Georgia,serif; letter-spacing:-.04em; }
.pg-section-head p { margin:0; color:#625b50; font-size:16px; line-height:1.55; }
.pg-paper-card {
  display:grid; grid-template-columns:190px 1fr; gap:26px;
  padding:26px; border:1px solid #D9CFBF; border-radius:15px;
  background:#FAF7EF; box-shadow:0 12px 30px rgba(31,26,17,.05);
}
.pg-paper-art {
  position:relative; min-height:180px; overflow:hidden; display:flex;
  flex-direction:column; align-items:flex-start; justify-content:space-between;
  padding:15px; border-radius:11px; color:#F4F1EA;
  background:
    linear-gradient(0deg,rgba(16,47,42,.95),rgba(16,47,42,.02) 72%),
    var(--pg-portrait) center 38%/cover;
}
.pg-paper-cover-title { max-width:170px; font:700 13px/1.3 Georgia,serif; }
.pg-paper-cover-tag { margin-bottom:5px; color:#DCCCA9; font:700 8px system-ui,sans-serif; letter-spacing:.14em; text-transform:uppercase; }
.pg-paper-pulse { width:100%; height:24px; flex:none; }
.pg-paper-pulse path { fill:none; stroke:#A7D3B7; stroke-width:1.6; stroke-linecap:round; stroke-linejoin:round; }
.pg-paper-label { color:var(--pg-amber); font:700 10px system-ui,sans-serif; letter-spacing:.16em; text-transform:uppercase; }
.pg-paper-title { margin:8px 0 12px; max-width:860px; color:#201e19; font:700 clamp(20px,2.5vw,29px)/1.2 Georgia,serif; }
.pg-paper-card p { color:#5f584e; line-height:1.55; margin:0 0 12px; }
.pg-paper-link { color:var(--pg-green); font-weight:750; text-decoration:none; }
.pg-paper-link:hover { text-decoration:underline; }
.pg-note { color:#766f62; font-size:12px; line-height:1.5; }
.pg-challenge-grid, .pg-feature-grid {
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:13px;
}
.pg-challenge, .pg-feature {
  min-height:175px; padding:20px; background:#FAF7EF;
  border:1px solid #DDD3C3; border-radius:12px;
}
.pg-icon {
  width:40px; height:40px; display:flex; align-items:center; justify-content:center;
  margin-bottom:18px; border-radius:10px; color:var(--pg-green);
  background:#E8EDE5; font:700 21px Georgia,serif;
}
.pg-challenge h3, .pg-feature h3 { margin:0 0 7px; color:#24211d; font:700 17px Georgia,serif; }
.pg-challenge p, .pg-feature p { margin:0; color:#655e53; font-size:13px; line-height:1.48; }
.pg-pipeline {
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px;
  position:relative;
}
.pg-stage {
  position:relative; min-height:215px; padding:20px 18px;
  border:1px solid #D7CEBF; border-radius:13px; background:#FAF7EF;
}
.pg-stage:not(:last-child)::after {
  content:"→"; position:absolute; z-index:2; right:-18px; top:50%;
  transform:translateY(-50%); display:flex; align-items:center; justify-content:center;
  width:28px; height:28px; border:1px solid #D0C6B6; border-radius:50%;
  color:var(--pg-green); background:var(--pg-paper); font-size:18px;
}
.pg-stage-num { color:var(--pg-red); font:700 12px system-ui,sans-serif; letter-spacing:.1em; }
.pg-stage h3 { margin:13px 0 8px; color:var(--pg-ink); font:700 20px Georgia,serif; }
.pg-stage p { margin:0; color:#625b50; font-size:13px; line-height:1.5; }
.pg-stage small { display:block; margin-top:11px; color:#7a7266; font-size:11px; line-height:1.4; }
.pg-callout {
  margin-top:16px; padding:16px 19px; border-left:3px solid var(--pg-green);
  background:#EAEFE7; color:#4C554B; font-size:13px; line-height:1.5;
}
.pg-callout strong { color:#243c34; }
.pg-feature { min-height:155px; }
.pg-feature.status { border-style:dashed; background:#F0EADF; }
.pg-status-tag { display:inline-block; margin-bottom:9px; color:#746648; font:700 9px system-ui,sans-serif; letter-spacing:.14em; text-transform:uppercase; }
.pg-bottom-cta {
  display:flex; align-items:center; justify-content:space-between; gap:25px;
  margin:12px 0 28px; padding:26px 30px; border-radius:14px;
  background:#163B37; color:#F4F1EA;
}
.pg-bottom-cta h2 { margin:0 0 7px; color:#F4F1EA; font:700 27px Georgia,serif; }
.pg-bottom-cta p { margin:0; color:#D0D9CF; font-size:13px; }
.pg-workspace-hero {
  position:relative; isolation:isolate;
  display:grid; grid-template-columns:minmax(0,.94fr) minmax(0,1.06fr);
  min-height:0; margin:10px 0 20px; overflow:hidden;
  border:1px solid #D8CEBD; border-radius:15px; background:#F4F1EA;
}
.pg-workspace-brand { position:relative; z-index:1; display:flex; align-items:center; gap:16px; min-width:0; padding:12px 10px 12px 30px; }
.pg-workspace-brand svg { width:62px; height:70px; flex:none; }
.stApp .pg-workspace-title { margin:0; color:#171613; font:800 clamp(30px,3.6vw,42px)/.95 Georgia,serif; letter-spacing:-.055em; white-space:nowrap; }
.pg-workspace-sub { margin-top:7px; color:#5C564B; font:700 9px system-ui,sans-serif; letter-spacing:.18em; }
.pg-workspace-photo {
  min-height:0; position:relative; overflow:hidden;
  background-color:#102F2A; background-image:var(--pg-workspace-banner);
  background-position:center center; background-size:100% auto; background-repeat:no-repeat;
}
.pg-upload-title { display:flex; align-items:center; gap:17px; margin:0 0 10px; }
.pg-upload-title svg { width:62px; height:62px; flex:none; color:var(--pg-green); }
.pg-upload-title h2 { margin:0 0 4px; font:700 24px Georgia,serif; color:#201f1b; }
.pg-upload-title p { margin:0; color:#6A6256; font-size:13px; }
.st-key-pg_upload_panel {
  min-height:280px; margin:0; padding:23px 24px 18px; box-sizing:border-box;
  border:1px solid #D4C9B7; border-radius:16px;
  background:
    radial-gradient(ellipse at 85% 100%,rgba(31,111,91,.08),transparent 38%),
    #FAF6ED; box-shadow:0 10px 28px rgba(31,26,17,.07);
}
.st-key-pg_analysis_section > [data-testid="stElementContainer"],
.st-key-pg_analysis_section > [data-testid="stElementContainer"] [data-testid="stMarkdown"],
.st-key-pg_analysis_section > [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"],
.st-key-pg_upload_panel [data-testid="stElementContainer"],
.st-key-pg_upload_panel [data-testid="stMarkdown"],
.st-key-pg_upload_panel [data-testid="stMarkdownContainer"],
.st-key-pg_upload_panel [data-testid="stFileUploader"],
.st-key-pg_upload_panel [data-testid="stFileUploaderDropzone"] {
  width:100% !important; max-width:100% !important; box-sizing:border-box !important;
}
.st-key-pg_upload_panel [data-testid="stFileUploaderDropzone"] {
  min-height:174px; padding:18px 20px; align-items:center;
  border:2px dashed #789184 !important;
  border-radius:12px !important; background:rgba(245,241,232,.88) !important;
  transition:border-color .18s ease, background .18s ease;
}
.st-key-pg_upload_panel [data-testid="stFileUploaderDropzone"]:hover {
  border-color:var(--pg-green) !important; background:#EDF2EB !important;
}
.st-key-pg_upload_panel [data-testid="stFileUploaderDropzone"] button {
  min-height:48px; border-radius:9px; background:var(--pg-green);
  border-color:var(--pg-green); color:#fff; font-weight:700;
  text-transform:capitalize;
}
.st-key-pg_upload_panel [data-testid="stFileUploaderDropzone"] button:hover {
  background:#185848; border-color:#185848; color:#fff;
}
.pg-upload-limits { margin:8px 0 0; color:#6F675A; font-size:11px; text-align:center; }
.pg-analysis-includes {
  height:100%; box-sizing:border-box; display:flex; flex-direction:column; justify-content:space-between;
  padding:23px 22px; border:1px solid #D8CEBD; border-radius:15px;
  background:#FAF7EF; box-shadow:0 9px 24px rgba(31,26,17,.05);
}
.pg-analysis-includes h3 { margin:0 0 17px; color:#211F1A; font:700 22px Georgia,serif; }
.pg-includes-list { display:grid; gap:12px; }
.pg-includes-item { display:flex; gap:9px; align-items:flex-start; color:#49463E; font:13px/1.4 system-ui,sans-serif; }
.pg-includes-check { flex:none; color:var(--pg-green); font-weight:800; }
.pg-includes-note { margin:17px 0 0; padding-top:13px; border-top:1px solid #D9CFBF; color:#766F62; font:italic 12px Georgia,serif; }
.st-key-pg_analysis_section {
  margin:0 0 20px; padding:18px; box-sizing:border-box;
  border:1px solid #D8CEBD; border-radius:15px;
  background:rgba(250,247,239,.58);
}
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] { align-items:stretch; }
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
  display:flex; flex-direction:column;
}
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlockBorderWrapper"],
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlockBorderWrapper"] > div,
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"],
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stElementContainer"],
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stMarkdown"],
.st-key-pg_analysis_section > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child [data-testid="stMarkdownContainer"] {
  height:100%; flex:1 1 auto;
}
@media (max-width: 950px) {
  .st-key-pg_hero_copy_wrap { min-height:430px; padding:32px 22px 28px 28px; }
  .pg-hero-copy { min-height:0; padding:0; }
  .stApp .pg-hero-title { font-size:clamp(36px,5vw,52px); }
  .pg-hero-art { min-height:430px; }
  .stApp .pg-hero-question { font-size:clamp(22px,3vw,30px); }
  .pg-workspace-hero { grid-template-columns:1fr; min-height:0; }
  .pg-workspace-photo { aspect-ratio:834 / 126; }
  .pg-workspace-brand { padding-left:20px; gap:12px; }
  .stApp .pg-workspace-title { font-size:clamp(26px,3vw,32px); }
  .pg-workspace-brand svg { width:60px; height:68px; }
  .pg-proof-strip { grid-template-columns:1fr; }
  .pg-proof-item { padding:13px 18px; border-right:0; border-bottom:1px solid #D5CCBD; }
  .pg-proof-item:last-child { border-bottom:0; }
  .pg-challenge-grid, .pg-feature-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .pg-pipeline { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .pg-stage:nth-child(2)::after { display:none; }
}
@media (max-width: 680px) {
  .pg-nav-brand strong { font-size:15px; }
  .st-key-pg_navigation [data-testid="stHorizontalBlock"] { gap:.15rem; }
  .st-key-pg_navigation [data-testid="column"] { min-width:0 !important; padding:0; }
  .st-key-pg_navigation [data-testid="column"]:first-child { flex:1 0 100% !important; }
  .st-key-pg_navigation [data-testid="column"]:not(:first-child) { flex:1 1 20% !important; }
  .st-key-pg_navigation [data-testid="stButton"] button { font-size:11px; padding:.3rem .1rem; white-space:nowrap; }
  .pg-nav-anchor { padding:9px 0 8px; font-size:11px; }
  .st-key-pg_overview_hero { background:linear-gradient(180deg,#F4F1EA 0%,#F4F1EA 46%,#102F2A 62%,#102F2A 100%); }
  .st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
  .st-key-pg_overview_hero > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:100% !important; }
  .st-key-pg_hero_copy_wrap { min-height:0; padding:32px 22px 24px; gap:18px !important; }
  .pg-hero-copy { min-height:0; padding:0; }
  .stApp .pg-hero-title { font-size:clamp(34px,9vw,44px); }
  .pg-hero-art { min-height:390px; }
  .pg-hero-art::before { background:linear-gradient(0deg,rgba(16,47,42,.86),transparent 44%); }
  .pg-frame-previews { top:20px; right:clamp(75px,13vw,190px); }
  .pg-art-card.visual { top:20px; right:14px; }
  .pg-art-card.review { right:14px; bottom:38px; }
  .pg-art-card.signal { right:14px; bottom:126px; width:145px; }
  .pg-paper-card { grid-template-columns:1fr; }
  .pg-paper-art { min-height:120px; }
  .pg-challenge-grid, .pg-feature-grid, .pg-pipeline { grid-template-columns:1fr; }
  .pg-stage::after { display:none !important; }
  .pg-workspace-hero { grid-template-columns:1fr; }
  .pg-workspace-brand { min-width:0; }
  .pg-workspace-photo { min-height:0; }
  .pg-bottom-cta { align-items:flex-start; flex-direction:column; }
}
</style>
"""

_SHIELD_MARK = """
<svg viewBox="0 0 64 72" role="img" aria-label="PulseGuard shield">
  <path d="M32 3 57 12v20c0 17-11 29-25 37C18 61 7 49 7 32V12L32 3Z"
        fill="#173D39" stroke="#1B1A17" stroke-width="2.5"/>
  <path d="M32 10 50 16v16c0 12-7 22-18 29-11-7-18-17-18-29V16l18-6Z"
        fill="none" stroke="#D8CBB4" stroke-width="1.5"/>
  <path d="M12 38h12l5-12 7 24 6-14h10"
        fill="none" stroke="#E8E1D3" stroke-width="3"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def _set_page(page: str) -> None:
    st.session_state["pulseguard_page"] = page
    st.query_params["page"] = page


def render_navigation(active_page: str) -> None:
    st.markdown(_PAGE_STYLES, unsafe_allow_html=True)
    st.markdown(
        f'<style>:root {{ --pg-portrait: url("{_portrait_data_uri()}"); '
        f'--pg-workspace-banner: url("{_workspace_banner_data_uri()}"); }}</style>',
        unsafe_allow_html=True,
    )
    with st.container(key="pg_navigation"):
        columns = st.columns([2.8, 1, 1, 1.15, 1.45], vertical_alignment="center")
        with columns[0]:
            st.markdown(
                f'<div class="pg-nav-brand">{_SHIELD_MARK}'
                '<strong>PULSEGUARD <span>AI</span></strong></div>',
                unsafe_allow_html=True,
            )
        with columns[1]:
            st.button(
                "Overview",
                key=f"pg_nav_overview_{active_page}",
                disabled=active_page == "overview",
                use_container_width=True,
                on_click=_set_page,
                args=("overview",),
            )
        with columns[2]:
            if active_page == "overview":
                st.markdown(
                    '<a class="pg-nav-anchor" href="#research">Research</a>',
                    unsafe_allow_html=True,
                )
            else:
                st.button(
                    "Research",
                    key="pg_nav_research_workspace",
                    use_container_width=True,
                    on_click=_set_page,
                    args=("overview",),
                )
        with columns[3]:
            if active_page == "overview":
                st.markdown(
                    '<a class="pg-nav-anchor" href="#methodology">Methodology</a>',
                    unsafe_allow_html=True,
                )
            else:
                st.button(
                    "Methodology",
                    key="pg_nav_methodology_workspace",
                    use_container_width=True,
                    on_click=_set_page,
                    args=("overview",),
                )
        with columns[4]:
            st.button(
                "Video Forensics",
                key=f"pg_nav_workspace_{active_page}",
                disabled=active_page == "workspace",
                use_container_width=True,
                on_click=_set_page,
                args=("workspace",),
            )


def render_overview() -> None:
    with st.container(key="pg_overview_hero"):
        hero_copy, hero_art = st.columns(
            [1.04, 0.96], gap="small", vertical_alignment="top"
        )
        with hero_copy:
            with st.container(key="pg_hero_copy_wrap"):
                st.markdown(
                    " ".join(
                        """
                        <section class="pg-hero-copy">
                          <span class="pg-eyebrow">Deepfake detection · Digital forensics</span>
                          <h1 class="pg-hero-title"><span class="brand-word">PULSEGUARD</span><span class="brand-ai">AI</span></h1>
                          <h2 class="pg-hero-question">Can You Trust What You See?</h2>
                          <div class="pg-hero-rule"></div>
                          <p>An intelligent video-forensics research project exploring digital-media authenticity through visual patterns, temporal consistency, video quality and remote physiological signals.</p>
                        </section>
                        """.split()
                    ),
                    unsafe_allow_html=True,
                )
                with st.container(key="pg_hero_cta_row"):
                    action_a, action_b = st.columns(
                        [1, 1], gap="small", vertical_alignment="center"
                    )
                    with action_a:
                        st.markdown(
                            '<a class="pg-cta-link" href="#research">Explore the Research <span>→</span></a>',
                            unsafe_allow_html=True,
                        )
                    with action_b:
                        st.button(
                            "Start Video Analysis  →",
                            key="overview_start_analysis",
                            type="primary",
                            on_click=_set_page,
                            args=("workspace",),
                        )
        with hero_art:
            hero_visual = """
            <div class="pg-hero-art" role="img" aria-label="Reference portrait with its original illustrative face mesh and scan graphics">
              <div class="pg-portrait"></div>
              <div class="pg-art-label">Trust · Verify · Investigate</div>
              <div class="pg-frame-previews" aria-label="Illustrative portrait crops, not analysis frames">
                <span class="pg-frame-thumb"></span><span class="pg-frame-thumb"></span><span class="pg-frame-thumb"></span>
              </div>
              <div class="pg-art-card visual">Visual Analysis<span>Temporal consistency</span></div>
              <div class="pg-art-card review">Deepfake?<span>Detect it.</span></div>
              <div class="pg-art-card signal">rPPG Physiology<span>Illustrative waveform</span>
                <svg viewBox="0 0 190 30" aria-hidden="true"><path d="M2 17h23l7-7 9 16 11-22 10 18 8-11 9 6h22l8-5 8 12 10-19 10 17 8-7h25"/></svg>
              </div>
              <div class="pg-art-caption">Reference portrait and mesh are illustrative · not video-analysis output</div>
              <svg class="pg-wave-lines" viewBox="0 0 800 82" preserveAspectRatio="none" aria-hidden="true">
                <path d="M0 50 Q90 18 180 50 T360 50 T540 50 T720 50 T900 50"/>
                <path d="M0 62 Q90 34 180 62 T360 62 T540 62 T720 62 T900 62"/>
                <path d="M0 72 Q90 50 180 72 T360 72 T540 72 T720 72 T900 72"/>
              </svg>
            </div>
            """
            st.markdown(
                " ".join(hero_visual.split()),
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="pg-proof-strip">
          <article class="pg-proof-item">
            <div class="pg-proof-kicker">Research foundation</div>
            <h3>Do deepfakes have a heartbeat?</h3>
            <p>Explore how remote photoplethysmography investigates subtle
            pulse-related colour changes in facial video.</p>
          </article>
          <article class="pg-proof-item">
            <div class="pg-proof-kicker">Why PulseGuard?</div>
            <h3>More than one signal</h3>
            <p>Study visual patterns, temporal evidence, signal quality and
            video reliability without hiding the limitations.</p>
          </article>
          <article class="pg-proof-item">
            <div class="pg-proof-kicker">A forensic workspace</div>
            <h3>Evidence you can inspect</h3>
            <p>Review frames, regions, measurements and report exports beside
            the model’s actual result.</p>
          </article>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <section class="pg-section" id="research">
          <div class="pg-section-head">
            <div class="pg-section-kicker">Research background</div>
            <h2>Investigating signals beneath the image</h2>
            <p>PulseGuard is inspired by research into whether physiological
            information can complement visual deepfake analysis. The cited paper
            investigates this question; PulseGuard’s implementation and outputs
            are separate and do not claim to reproduce or validate the paper’s results.</p>
          </div>
          <article class="pg-paper-card">
            <div class="pg-paper-art" role="img" aria-label="Photographic research feature visual">
              <div><div class="pg-paper-cover-tag">Research feature</div>
                <div class="pg-paper-cover-title">Do deepfakes have a heartbeat?</div></div>
              <svg class="pg-paper-pulse" viewBox="0 0 190 24" aria-hidden="true">
                <path d="M0 13h28l8-6 8 14 10-19 10 17 8-9 10 5h30l8-6 8 12 10-18 10 16 8-6h24"/>
              </svg>
            </div>
            <div>
              <div class="pg-paper-label">Featured paper · Research motivation</div>
              <h3 class="pg-paper-title">“Do deepfakes have a heartbeat? Detecting deepfake videos using remote photoplethysmography.”</h3>
              <p>Deepfake systems can alter facial appearance and video content in ways
              that are difficult to identify by visual inspection alone. Remote
              photoplethysmography (rPPG) studies subtle changes in facial skin colour
              over time that may carry pulse-related information. The cited work
              investigates whether these signals can help distinguish authentic and
              manipulated videos.</p>
              <p class="pg-note">PulseGuard independently implements POS-style regional
              signal measurements as supporting evidence. It does not claim that weak
              signals prove manipulation or that this app reproduces the paper’s findings.</p>
              <a class="pg-paper-link" href="{_RESEARCH_URL}" target="_blank" rel="noopener noreferrer">
                Read the original paper ↗
              </a>
            </div>
          </article>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <section class="pg-section" id="challenges">
          <div class="pg-section-head">
            <div class="pg-section-kicker">Why it matters</div>
            <h2>Beyond What the Eye Can See</h2>
            <p>Authenticity analysis is difficult because visual artifacts are not
            always obvious, and every measurement depends on the quality of the source.</p>
          </div>
          <div class="pg-challenge-grid">
            <article class="pg-challenge"><div class="pg-icon">◉</div>
              <h3>Appearance changes</h3><p>Manipulated faces can preserve an overall
              likeness while altering fine details, texture or blending around the face.</p></article>
            <article class="pg-challenge"><div class="pg-icon">↔</div>
              <h3>Temporal irregularities</h3><p>Frame-to-frame evidence can reveal
              changes that a single still image cannot show.</p></article>
            <article class="pg-challenge"><div class="pg-icon">≈</div>
              <h3>Signal reliability</h3><p>Motion, lighting and occlusion can obscure
              weak pulse-related colour variation.</p></article>
            <article class="pg-challenge"><div class="pg-icon">▤</div>
              <h3>Compression & quality</h3><p>Blur, low resolution and re-encoding
              affect both visual detail and physiological measurements.</p></article>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <section class="pg-section" id="methodology">
          <div class="pg-section-head">
            <div class="pg-section-kicker">How PulseGuard works</div>
            <h2>Four connected views of one video</h2>
            <p>Each stage contributes a different kind of evidence. Supporting
            measurements are displayed separately from the trained model output.</p>
          </div>
          <div class="pg-pipeline">
            <article class="pg-stage"><div class="pg-stage-num">01 — VISUAL ANALYSIS</div>
              <h3>Learned patterns</h3><p>The existing five-fold EfficientNet-B0 +
              BiLSTM checkpoint analyzes sampled face crops from the full video.</p>
              <small>Operational model · unchanged trained weights</small></article>
            <article class="pg-stage"><div class="pg-stage-num">02 — TEMPORAL CONSISTENCY</div>
              <h3>Evidence over time</h3><p>Sequence scores are summarized with
              mean, spread, threshold crossings and consecutive suspicious windows.</p>
              <small>This checkpoint may return one whole-video score rather than
              multiple sliding windows.</small></article>
            <article class="pg-stage"><div class="pg-stage-num">03 — PHYSIOLOGICAL ANALYSIS</div>
              <h3>Regional rPPG</h3><p>POS-style measurements examine forehead and
              cheek colour signals, spectra and cross-region compatibility.</p>
              <small>Supporting research measurements; not fused into a trained
              multimodal classifier.</small></article>
            <article class="pg-stage"><div class="pg-stage-num">04 — VIDEO QUALITY</div>
              <h3>Input reliability</h3><p>Lighting, sharpness, motion, face
              visibility and region measurements help describe evidence quality.</p>
              <small>Quality can limit interpretation; it is not proof of manipulation.</small></article>
          </div>
          <div class="pg-callout"><strong>What the result means:</strong> PulseGuard
          combines the trained visual model, POS/rPPG physiological consistency, and
          per-frame forensic evidence (with input quality gating) to produce its
          REAL/FAKE decision, alongside reliability and frame-level measurements.</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <section class="pg-section" id="capabilities">
          <div class="pg-section-head">
            <div class="pg-section-kicker">What makes PulseGuard different</div>
            <h2>Built for inspectable evidence</h2>
          </div>
          <div class="pg-feature-grid">
            <article class="pg-feature"><div class="pg-icon">01</div><h3>Full-video model</h3>
              <p>Five-fold EfficientNet-B0 + BiLSTM inference with the existing checkpoints.</p></article>
            <article class="pg-feature"><div class="pg-icon">02</div><h3>Frame inspection</h3>
              <p>Browse analyzed frames, face regions, score details and image diagnostics.</p></article>
            <article class="pg-feature"><div class="pg-icon">03</div><h3>Regional signal views</h3>
              <p>Inspect POS waveforms, frequency views and cross-region measurements.</p></article>
            <article class="pg-feature"><div class="pg-icon">04</div><h3>Quality context</h3>
              <p>Review face coverage, sharpness, lighting, motion and signal reliability.</p></article>
            <article class="pg-feature"><div class="pg-icon">05</div><h3>Evidence reports</h3>
              <p>Export the measured analysis as JSON or a self-contained HTML evidence pack.</p></article>
            <article class="pg-feature status"><div class="pg-status-tag">Research objective</div>
              <h3>Trained multimodal fusion</h3>
              <p>Visual and physiological measurements are not yet combined by a
              leakage-safe trained fusion model in this workspace.</p></article>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    end_copy, end_action = st.columns([3, 1], vertical_alignment="center")
    with end_copy:
        st.markdown(
            """
            <div class="pg-bottom-cta">
              <div><h2>Ready to inspect a video?</h2>
              <p>Open the existing forensic workspace and analyze your own media.</p></div>
              <div class="pg-note">Local visual analysis · real model output · inspectable evidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with end_action:
        st.button(
            "Enter Video Forensics  →",
            key="overview_bottom_analysis",
            type="primary",
            use_container_width=True,
            on_click=_set_page,
            args=("workspace",),
        )


def render_workspace_banner() -> None:
    banner = f"""
        <section class="pg-workspace-hero">
          <div class="pg-workspace-brand">
            {_SHIELD_MARK}
            <div>
              <h1 class="pg-workspace-title">PULSEGUARD <span>AI</span></h1>
              <div class="pg-workspace-sub">DEEPFAKE DETECTION · DIGITAL FORENSICS</div>
            </div>
          </div>
          <div class="pg-workspace-photo" role="img"
               aria-label="Reference banner with the portrait, filmstrip, and waveform"></div>
        </section>
        """
    st.markdown(" ".join(banner.split()), unsafe_allow_html=True)


def render_analysis_includes() -> None:
    panel = """
      <aside class="pg-analysis-includes">
        <h3>Analysis includes</h3>
        <div class="pg-includes-list">
          <div class="pg-includes-item"><span class="pg-includes-check">✓</span><span>EfficientNet-B0 + BiLSTM full-video visual model</span></div>
          <div class="pg-includes-item"><span class="pg-includes-check">✓</span><span>Frame inspection, face mesh and regional visual evidence</span></div>
          <div class="pg-includes-item"><span class="pg-includes-check">✓</span><span>POS-based forehead and cheek physiology measurements</span></div>
          <div class="pg-includes-item"><span class="pg-includes-check">✓</span><span>Video quality, reliability indicators and evidence reports</span></div>
        </div>
        <p class="pg-includes-note">The final verdict combines the trained visual model, POS/rPPG physiological consistency, and per-frame forensic evidence.</p>
      </aside>
    """
    st.markdown(" ".join(panel.split()), unsafe_allow_html=True)


def render_upload_panel_intro() -> None:
    st.markdown(
        """
        <div class="pg-upload-title">
          <svg viewBox="0 0 64 64" role="img" aria-label="Upload video">
            <path d="M18 45h-2a11 11 0 0 1-1-22 17 17 0 0 1 32-3 13 13 0 0 1 3 25h-4"
                  fill="none" stroke="#1F6F5B" stroke-width="4" stroke-linecap="round"/>
            <path d="M32 56V31m0 0L22 41m10-10 10 10"
                  fill="none" stroke="#1F6F5B" stroke-width="4" stroke-linecap="round"
                  stroke-linejoin="round"/>
          </svg>
          <div>
            <h2>Upload a video for forensic analysis</h2>
            <p>Drag and drop your video here, or use Browse Files to select it.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
