"""Cinematic forensic opening sequence for PulseGuard AI."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components


_INTRO_COMPONENT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {
    --bg: #0B100E;
    --bg2: #111A16;
    --green: #6FAF88;
    --muted: #456B55;
    --text: #F1F3EF;
    --text2: #9BA89F;
    --border: rgba(255, 255, 255, 0.10);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100vw; height: 100vh; overflow: hidden;
    background: radial-gradient(circle at 50% 45%, var(--bg2) 0%, var(--bg) 72%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }
  .stage {
    position: relative; width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden;
    transition: opacity 0.7s ease;
  }
  .stage.fade-out { opacity: 0; }

  .grid-overlay {
    position: absolute; inset: 0; pointer-events: none;
    background-image:
      linear-gradient(to right, rgba(111,175,136,0.035) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(111,175,136,0.035) 1px, transparent 1px);
    background-size: 48px 48px;
    mask-image: radial-gradient(circle at center, black 35%, transparent 85%);
  }
  .scanlines {
    position: absolute; inset: 0; pointer-events: none;
    background: repeating-linear-gradient(
      to bottom,
      rgba(255,255,255,0.014) 0px,
      rgba(255,255,255,0.014) 1px,
      transparent 1px,
      transparent 4px
    );
  }

  .top-bar {
    position: absolute; top: 24px; left: 32px; right: 32px; z-index: 20;
    display: flex; justify-content: space-between; align-items: center;
  }
  .sys-tag {
    font-size: 11px; letter-spacing: 0.24em; color: var(--text2);
    text-transform: uppercase;
  }
  .controls { display: flex; gap: 10px; align-items: center; }
  .ctrl-btn {
    background: rgba(17, 26, 22, 0.82);
    border: 1px solid var(--border);
    color: var(--text2);
    font-size: 11px; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 8px 15px; border-radius: 999px;
    cursor: pointer;
    transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  }
  .ctrl-btn:hover {
    color: var(--text); border-color: var(--green);
    background: rgba(111, 175, 136, 0.12);
  }
  .ctrl-btn.sound-on {
    color: var(--green); border-color: rgba(111, 175, 136, 0.6);
  }

  /* Scene 1: Slower, smoother ECG Waveform */
  .ecg-wrap {
    position: absolute; width: min(720px, 86vw); height: 150px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    opacity: 0;
    animation: ecgLifecycle 8.6s ease forwards;
  }
  .ecg-svg { width: 100%; height: 115px; overflow: visible; }
  .ecg-path {
    fill: none; stroke: var(--green); stroke-width: 2.1;
    stroke-linecap: round; stroke-linejoin: round;
    filter: drop-shadow(0 0 8px rgba(111, 175, 136, 0.55));
    stroke-dasharray: 960; stroke-dashoffset: 960;
    animation: drawEcg 3.05s cubic-bezier(0.22, 0.75, 0.25, 1) 0.2s forwards;
  }
  .signal-pill {
    margin-top: 10px;
    font-size: 10px; letter-spacing: 0.28em; color: var(--green);
    opacity: 0;
    animation: fadeInOut 2.6s ease 0.45s forwards;
  }

  /* Scene 2: Refined Facial Forensic Mesh */
  .face-wrap {
    position: absolute; width: 280px; height: 340px;
    display: flex; align-items: center; justify-content: center;
    opacity: 0;
    animation: faceLifecycle 8.6s ease forwards;
  }
  .face-svg { width: 250px; height: 300px; }
  .face-outline {
    fill: none; stroke: rgba(111, 175, 136, 0.55); stroke-width: 1.25;
    stroke-dasharray: 820; stroke-dashoffset: 820;
    animation: drawFace 1.75s ease 2.35s forwards;
  }
  .face-feature {
    fill: none; stroke: rgba(111, 175, 136, 0.62); stroke-width: 1.05;
    stroke-linecap: round; stroke-linejoin: round;
  }
  .mesh-line {
    fill: none; stroke: rgba(111, 175, 136, 0.26); stroke-width: 0.75;
  }
  .mesh-node {
    fill: var(--green); opacity: 0.88;
    filter: drop-shadow(0 0 3px rgba(111, 175, 136, 0.7));
  }
  .scan-beam {
    position: absolute; left: 12px; right: 12px; height: 2px;
    background: linear-gradient(90deg, transparent, var(--green), transparent);
    box-shadow: 0 0 16px rgba(111, 175, 136, 0.9);
    opacity: 0;
    animation: scanSweep 2.1s ease-in-out 2.55s forwards;
  }
  .scan-status {
    position: absolute; bottom: -46px; text-align: center; width: 340px;
    font-size: 10px; letter-spacing: 0.22em; color: var(--text2); line-height: 1.75;
    opacity: 0;
    animation: statusFade 2.2s ease 2.6s forwards;
  }
  .scan-status span { color: var(--green); display: block; }

  /* Scene 3 & 4: Brand Reveal + Tagline */
  .brand-wrap {
    position: relative; z-index: 10; text-align: center; padding: 0 24px;
    opacity: 0; transform: translateY(10px);
    animation: brandReveal 1.1s cubic-bezier(0.22, 1, 0.36, 1) 4.75s forwards;
  }
  .brand-title {
    font-size: clamp(36px, 5.4vw, 66px);
    font-weight: 700; letter-spacing: 0.24em;
    color: var(--text);
    text-shadow: 0 0 30px rgba(111, 175, 136, 0.24);
  }
  .brand-title .ai { color: var(--green); }
  .brand-sub {
    margin-top: 12px;
    font-size: 12px; letter-spacing: 0.32em; color: var(--text2);
    text-transform: uppercase;
    opacity: 0;
    animation: simpleFade 0.9s ease 5.35s forwards;
  }
  .tagline-wrap {
    margin-top: 34px;
    opacity: 0; transform: translateY(8px);
    animation: taglineReveal 0.95s ease 6.55s forwards;
  }
  .tagline-quote {
    font-size: clamp(18px, 2.2vw, 24px);
    font-weight: 400; font-style: italic; color: var(--text);
    letter-spacing: 0.03em;
  }
  .tagline-sub {
    margin-top: 10px;
    font-size: 11px; letter-spacing: 0.28em; color: var(--green);
    text-transform: uppercase;
  }

  .progress-track {
    position: absolute; bottom: 0; left: 0; right: 0; height: 3px;
    background: rgba(255,255,255,0.06); z-index: 20;
  }
  .progress-fill {
    height: 100%; width: 0%;
    background: linear-gradient(90deg, var(--muted), var(--green));
    animation: progressRun 8.6s linear forwards;
  }

  @keyframes drawEcg { to { stroke-dashoffset: 0; } }
  @keyframes drawFace { to { stroke-dashoffset: 0; } }
  @keyframes ecgLifecycle {
    0% { opacity: 0; }
    8% { opacity: 1; }
    48% { opacity: 1; transform: scale(1); }
    62% { opacity: 0.13; transform: scale(1.06); }
    100% { opacity: 0.09; transform: scale(1.08); }
  }
  @keyframes fadeInOut {
    0% { opacity: 0; }
    25% { opacity: 1; }
    80% { opacity: 1; }
    100% { opacity: 0; }
  }
  @keyframes faceLifecycle {
    0%, 24% { opacity: 0; transform: scale(0.95); }
    31% { opacity: 1; transform: scale(1); }
    50% { opacity: 1; transform: scale(1); }
    64% { opacity: 0.13; transform: scale(1.06); }
    100% { opacity: 0.09; transform: scale(1.08); }
  }
  @keyframes scanSweep {
    0% { top: 24px; opacity: 0; }
    15% { opacity: 1; }
    85% { opacity: 1; }
    100% { top: 295px; opacity: 0; }
  }
  @keyframes statusFade {
    0% { opacity: 0; }
    20% { opacity: 1; }
    80% { opacity: 1; }
    100% { opacity: 0; }
  }
  @keyframes brandReveal { to { opacity: 1; transform: translateY(0); } }
  @keyframes simpleFade { to { opacity: 1; } }
  @keyframes taglineReveal { to { opacity: 1; transform: translateY(0); } }
  @keyframes progressRun { to { width: 100%; } }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="grid-overlay"></div>
    <div class="scanlines"></div>

    <div class="top-bar">
      <div class="sys-tag">PULSEGUARD · FORENSIC ENGINE</div>
      <div class="controls">
        <button class="ctrl-btn sound-on" id="soundBtn" type="button">SOUND: ON</button>
        <button class="ctrl-btn" id="skipBtn" type="button">SKIP INTRO &rarr;</button>
      </div>
    </div>

    <!-- Scene 1: Slower ECG Signal -->
    <div class="ecg-wrap">
      <svg class="ecg-svg" viewBox="0 0 600 110" aria-hidden="true">
        <path class="ecg-path" d="M10 60 H165 L182 46 L196 72 L214 18 L232 94 L248 48 L262 60 H355 L370 48 L384 70 L400 24 L416 90 L432 50 L446 60 H590"/>
      </svg>
      <div class="signal-pill">SIGNAL DETECTED</div>
    </div>

    <!-- Scene 2: Anatomically Proportioned Facial Forensic Mesh -->
    <div class="face-wrap">
      <svg class="face-svg" viewBox="0 0 250 300" aria-hidden="true">
        <!-- Head / Jawline contour -->
        <path class="face-outline" d="M125 28 C78 28 50 68 50 124 C50 176 68 220 96 248 C108 260 117 266 125 266 C133 266 142 260 154 248 C182 220 200 176 200 124 C200 68 172 28 125 28 Z"/>
        <!-- Eyebrows -->
        <path class="face-feature" d="M72 104 Q92 94 112 103"/>
        <path class="face-feature" d="M138 103 Q158 94 178 104"/>
        <!-- Eyes -->
        <path class="face-feature" d="M76 118 Q93 110 110 118 Q93 125 76 118 Z"/>
        <path class="face-feature" d="M140 118 Q157 110 174 118 Q157 125 140 118 Z"/>
        <!-- Nose bridge & base -->
        <path class="face-feature" d="M125 106 L125 154 M114 162 Q125 168 136 162"/>
        <!-- Lips -->
        <path class="face-feature" d="M98 196 Q125 188 152 196 Q125 208 98 196 Z"/>
        <!-- Forensic Triangulated Mesh -->
        <path class="mesh-line" d="
          M125 48 L92 66 L58 104 M125 48 L158 66 L192 104 M92 66 L158 66
          M92 66 L93 118 M158 66 L157 118 M125 48 L125 106
          M58 104 L76 118 L62 156 L82 170 L114 162
          M192 104 L174 118 L188 156 L168 170 L136 162
          M93 118 L125 106 L157 118 M93 118 L82 170 M157 118 L168 170
          M82 170 L98 196 L125 234 L152 196 L168 170
          M114 162 L98 196 M136 162 L152 196 M125 166 L125 196 M125 204 L125 266
          M62 156 L78 214 L125 266 M188 156 L172 214 L125 266
          M78 214 L98 196 M172 214 L152 196
        "/>
        <!-- Landmark Nodes -->
        <circle class="mesh-node" cx="125" cy="48" r="2"/>
        <circle class="mesh-node" cx="92" cy="66" r="2"/>
        <circle class="mesh-node" cx="158" cy="66" r="2"/>
        <circle class="mesh-node" cx="58" cy="104" r="2"/>
        <circle class="mesh-node" cx="192" cy="104" r="2"/>
        <circle class="mesh-node" cx="93" cy="118" r="2.2"/>
        <circle class="mesh-node" cx="157" cy="118" r="2.2"/>
        <circle class="mesh-node" cx="125" cy="106" r="2"/>
        <circle class="mesh-node" cx="125" cy="164" r="2"/>
        <circle class="mesh-node" cx="62" cy="156" r="2"/>
        <circle class="mesh-node" cx="188" cy="156" r="2"/>
        <circle class="mesh-node" cx="82" cy="170" r="2"/>
        <circle class="mesh-node" cx="168" cy="170" r="2"/>
        <circle class="mesh-node" cx="98" cy="196" r="2"/>
        <circle class="mesh-node" cx="152" cy="196" r="2"/>
        <circle class="mesh-node" cx="125" cy="234" r="2"/>
        <circle class="mesh-node" cx="125" cy="266" r="2"/>
      </svg>
      <div class="scan-beam"></div>
      <div class="scan-status">
        <span>VISUAL ANALYSIS INITIALIZED</span>
        <span>PHYSIOLOGICAL SIGNAL DETECTED</span>
      </div>
    </div>

    <!-- Scene 3 & 4: Brand & Tagline -->
    <div class="brand-wrap">
      <div class="brand-title">PULSEGUARD <span class="ai">AI</span></div>
      <div class="brand-sub">VIDEO AUTHENTICITY INTELLIGENCE</div>
      <div class="tagline-wrap">
        <div class="tagline-quote">&ldquo;Seeing is no longer believing.&rdquo;</div>
        <div class="tagline-sub">MULTIMODAL DEEPFAKE FORENSICS</div>
      </div>
    </div>

    <div class="progress-track"><div class="progress-fill"></div></div>
  </div>

<script>
(function() {
  let audioCtx = null;
  let masterGain = null;
  let soundEnabled = true;
  let finished = false;
  const timers = [];

  function updateSoundLabel() {
    const btn = document.getElementById("soundBtn");
    if (!soundEnabled) {
      btn.textContent = "SOUND: OFF";
      btn.classList.remove("sound-on");
      return;
    }
    if (audioCtx && audioCtx.state === "running") {
      btn.textContent = "SOUND: ON";
    } else {
      btn.textContent = "TAP FOR SOUND";
    }
    btn.classList.add("sound-on");
  }

  function initAudio() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return Promise.resolve(false);
    if (!audioCtx) {
      audioCtx = new AC();
      const comp = audioCtx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.knee.value = 12;
      comp.ratio.value = 6;
      masterGain = audioCtx.createGain();
      masterGain.gain.value = soundEnabled ? 1.8 : 0.0;
      masterGain.connect(comp);
      comp.connect(audioCtx.destination);
      audioCtx.onstatechange = updateSoundLabel;
    }
    if (audioCtx.state === "suspended") {
      return audioCtx.resume().then(() => {
        updateSoundLabel();
        return audioCtx.state === "running";
      }).catch(() => false);
    }
    updateSoundLabel();
    return Promise.resolve(audioCtx.state === "running");
  }

  function completeIntro() {
    if (finished) return;
    finished = true;
    timers.forEach(clearTimeout);
    const stage = document.getElementById("stage");
    stage.classList.add("fade-out");
    setTimeout(() => {
      try {
        const parentBtn = window.parent.document.querySelector(
          '.st-key-pg_intro_continue button'
        );
        if (parentBtn) {
          parentBtn.click();
          return;
        }
      } catch (e) {}
    }, 550);
  }

  function playFilteredTone(freq, dur, gainVal, type="sine", endFreq=null, cutoff=600, attack=0.05) {
    if (!soundEnabled || !audioCtx || !masterGain || audioCtx.state !== "running") return;
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const filter = audioCtx.createBiquadFilter();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, now + dur);
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(cutoff, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainVal, now + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(filter);
    filter.connect(gain);
    gain.connect(masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.04);
  }

  function playAmbientPad() {
    playFilteredTone(55, 4.5, 0.24, "sine", null, 240, 0.6);
    playFilteredTone(82.4, 4.5, 0.14, "triangle", null, 320, 0.8);
  }

  function playHeartbeat() {
    playFilteredTone(72, 0.24, 0.65, "sine", 38, 200, 0.012);
    setTimeout(() => playFilteredTone(58, 0.26, 0.45, "sine", 34, 180, 0.012), 210);
  }

  function playScanShimmer() {
    playFilteredTone(220, 1.8, 0.11, "sine", 330, 750, 0.25);
    playFilteredTone(440, 1.8, 0.07, "sine", 554.37, 950, 0.3);
  }

  function playBrandChord() {
    playFilteredTone(110, 2.5, 0.26, "triangle", null, 520, 0.18);
    playFilteredTone(164.81, 2.5, 0.18, "sine", null, 680, 0.22);
    playFilteredTone(220, 2.6, 0.15, "sine", null, 850, 0.25);
    playFilteredTone(277.18, 2.6, 0.10, "sine", null, 950, 0.3);
  }

  const soundBtn = document.getElementById("soundBtn");
  soundBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const wasSuspended = !audioCtx || audioCtx.state !== "running";
    if (wasSuspended) {
      soundEnabled = true;
    } else {
      soundEnabled = !soundEnabled;
    }
    initAudio().then((running) => {
      if (masterGain && audioCtx) {
        masterGain.gain.setTargetAtTime(soundEnabled ? 1.8 : 0.0, audioCtx.currentTime, 0.04);
      }
      updateSoundLabel();
      if (soundEnabled && running) {
        playAmbientPad();
        playHeartbeat();
      }
    });
  });

  document.getElementById("skipBtn").addEventListener("click", completeIntro);

  // Attempt automatic audio start; if browser blocks ungestured autoplay, unlock on first tap/click anywhere.
  initAudio();
  const unlock = () => {
    if (!soundEnabled) return;
    initAudio().then((running) => {
      if (running) {
        playAmbientPad();
        playHeartbeat();
      }
    });
  };
  document.addEventListener("pointerdown", unlock, { once: true });
  document.addEventListener("keydown", unlock, { once: true });

  timers.push(setTimeout(playAmbientPad, 150));
  timers.push(setTimeout(playHeartbeat, 750));
  timers.push(setTimeout(playHeartbeat, 1950));
  timers.push(setTimeout(playScanShimmer, 2550));
  timers.push(setTimeout(playHeartbeat, 3300));
  timers.push(setTimeout(playBrandChord, 4750));
  timers.push(setTimeout(completeIntro, 8650));
})();
</script>
</body>
</html>
"""


def _mark_intro_completed() -> None:
    st.session_state["pg_intro_completed"] = True


def render_cinematic_intro() -> None:
    """Render the one-time full-screen cinematic opening sequence before Overview."""
    st.markdown(
        """
        <style>
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {
          display: none !important;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        .block-container {
          padding: 0 !important;
          margin: 0 !important;
          max-width: 100vw !important;
          width: 100vw !important;
          height: 100vh !important;
          overflow: hidden !important;
          background: #0B100E !important;
        }
        [data-testid="stIFrame"],
        iframe {
          position: fixed !important;
          inset: 0 !important;
          width: 100vw !important;
          height: 100vh !important;
          border: 0 !important;
          z-index: 9990 !important;
        }
        .st-key-pg_intro_continue {
          position: fixed; bottom: 16px; right: 24px; z-index: 9999;
        }
        .st-key-pg_intro_continue button {
          background: rgba(17, 26, 22, 0.85) !important;
          color: #9BA89F !important;
          border: 1px solid rgba(255,255,255,0.12) !important;
          border-radius: 999px !important;
          font-size: 11px !important;
          letter-spacing: 0.1em !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    components.html(_INTRO_COMPONENT_HTML, height=900, scrolling=False)
    with st.container(key="pg_intro_continue"):
        st.button(
            "Enter PulseGuard AI →",
            key="pg_intro_enter_btn",
            on_click=_mark_intro_completed,
        )


def _mark_briefing_completed() -> None:
    st.session_state["pg_briefing_completed"] = True


def render_briefing_video() -> None:
    """Render the post-intro full-screen real-world deepfake documentary briefing."""
    import base64
    from pathlib import Path

    video_path = (
        Path(__file__).resolve().parent.parent
        / "assets/videos/deepfake_news_context.mp4"
    )
    if not video_path.is_file():
        st.session_state["pg_briefing_completed"] = True
        return

    video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
    st.markdown(
        """
        <style>
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] { display: none !important; }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        .block-container {
          padding: 0 !important; margin: 0 !important;
          max-width: 100vw !important; width: 100vw !important;
          height: 100vh !important; overflow: hidden !important;
          background: #0B100E !important;
        }
        [data-testid="stIFrame"],
        iframe {
          position: fixed !important; inset: 0 !important;
          width: 100vw !important; height: 100vh !important;
          border: 0 !important; z-index: 9990 !important;
        }
        .st-key-pg_briefing_continue {
          position: fixed; bottom: 20px; right: 24px; z-index: 9999;
        }
        .st-key-pg_briefing_continue button {
          background: rgba(17, 26, 22, 0.88) !important;
          color: #F1F3EF !important;
          border: 1px solid rgba(111, 175, 136, 0.65) !important;
          border-radius: 999px !important;
          font-size: 12px !important; font-weight: 700 !important;
          letter-spacing: 0.08em !important; padding: 0.45rem 1.2rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    components.html(
        f"""
        <!DOCTYPE html>
        <html><head><style>
        html, body {{
          margin: 0; padding: 0; width: 100vw; height: 100vh;
          background: #0B100E; overflow: hidden;
          display: flex; align-items: center; justify-content: center;
        }}
        .wrap {{
          width: 100vw; height: 100vh; position: relative;
          display: flex; align-items: center; justify-content: center;
          transition: opacity 0.65s ease;
        }}
        .wrap.fade-out {{ opacity: 0; }}
        video {{
          width: 100vw; height: 100vh; object-fit: contain;
          background: #0B100E; display: block;
        }}
        </style></head>
        <body>
          <div class="wrap" id="bwrap">
            <video id="briefingVid" autoplay playsinline controls>
              <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
            </video>
          </div>
          <script>
            const v = document.getElementById("briefingVid");
            const wrap = document.getElementById("bwrap");
            function goOverview() {{
              wrap.classList.add("fade-out");
              setTimeout(() => {{
                try {{
                  const btn = window.parent.document.querySelector(
                    ".st-key-pg_briefing_continue button"
                  );
                  if (btn) btn.click();
                }} catch (e) {{}}
              }}, 550);
            }}
            v.addEventListener("ended", goOverview);
          </script>
        </body></html>
        """,
        height=900,
        scrolling=False,
    )
    with st.container(key="pg_briefing_continue"):
        st.button(
            "Continue to Overview →",
            key="pg_briefing_enter_btn",
            on_click=_mark_briefing_completed,
        )


def play_audio_alert(event_type: str) -> None:
    """Play a subtle Web Audio API alert for analysis start or final verdict.

    event_type: 'start' | 'fake' | 'real' | 'inconclusive'
    """
    if event_type not in {"start", "fake", "real", "inconclusive"}:
        return
    components.html(
        f"""
        <!DOCTYPE html>
        <html><body style="margin:0;padding:0;background:transparent;">
        <script>
        (function() {{
          const kind = "{event_type}";
          const AC = window.AudioContext || window.webkitAudioContext;
          if (!AC) return;
          const ctx = new AC();
          function tone(freq, startOffset, dur, gainVal, type="sine", endFreq=null) {{
            const now = ctx.currentTime + startOffset;
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = type;
            osc.frequency.setValueAtTime(freq, now);
            if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, now + dur);
            gain.gain.setValueAtTime(0.0001, now);
            gain.gain.exponentialRampToValueAtTime(gainVal, now + 0.02);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now);
            osc.stop(now + dur + 0.03);
          }}
          function trigger() {{
            if (kind === "start") {{
              // Loop heartbeat-style lub-dub pulse until analysis finishes
              const beat = () => {{
                tone(72, 0.0, 0.16, 0.30, "sine", 40);
                tone(58, 0.18, 0.18, 0.20, "sine", 34);
              }};
              beat();
              const iv = setInterval(beat, 1150);
              window.addEventListener("unload", () => clearInterval(iv));
            }} else if (kind === "fake") {{
              // Two-tone warning
              tone(520, 0.0, 0.18, 0.18, "triangle");
              tone(390, 0.20, 0.28, 0.20, "triangle");
            }} else if (kind === "real") {{
              // Soft confirmation tone
              tone(440, 0.0, 0.18, 0.14, "sine");
              tone(554.37, 0.14, 0.28, 0.15, "sine");
            }} else {{
              // Neutral INCONCLUSIVE notification
              tone(349.23, 0.0, 0.24, 0.13, "sine");
            }}
          }}
          if (ctx.state === "suspended") {{
            ctx.resume().then(trigger).catch(() => {{}});
          }} else {{
            trigger();
          }}
        }})();
        </script>
        </body></html>
        """,
        height=0,
        scrolling=False,
    )
