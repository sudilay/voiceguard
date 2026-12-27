"""Gradio web demo: upload or record a clip, pick a model (or compare), get real / AI-generated."""
from __future__ import annotations

import html
import math

import gradio as gr

from .detector import Detector

# Models shown on the website (the API still serves every version under models/).
UI_MODELS = {
    "v1": "Classic",
    "v2": "Modern",
    "v3": "Accent-aware",
}
COMPARE = "compare"

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
).set(
    body_background_fill="#f7f7f8",
    block_border_width="0px",
    block_shadow="none",
    block_background_fill="#ffffff",
    button_primary_background_fill="#111827",
    button_primary_background_fill_hover="#1f2937",
    button_primary_text_color="#ffffff",
)

CSS = """
.gradio-container { max-width: 560px !important; margin: 0 auto !important; padding-top: 48px !important; }
#vg-head h1 { font-size: 28px; font-weight: 650; letter-spacing: -0.02em; margin: 0; }
#vg-head p { color: #6b7280; margin: 4px 0 0; font-size: 15px; }
#vg-head, #vg-result, #vg-note, #vg-head .html-container, #vg-result .html-container, #vg-note .html-container { padding: 0 !important; }
#vg-audio { border: 1px solid #e5e7eb !important; border-radius: 16px !important; overflow: hidden; }
#vg-model { background: transparent !important; padding: 0 !important; }
#vg-model .wrap { gap: 0; display: grid !important; grid-template-columns: repeat(4, 1fr);
                  background: #ececef; border-radius: 12px; padding: 4px; }
#vg-model label { justify-content: center; border-radius: 9px !important; padding: 8px 0 !important;
                  font-size: 14px; background: transparent !important; box-shadow: none !important; color: #4b5563; }
#vg-model label.selected { background: #fff !important; color: #111827; font-weight: 550;
                           box-shadow: 0 1px 2px rgba(0,0,0,.08) !important; }
#vg-model input { display: none !important; }
#vg-check { height: 46px; font-size: 15px; }
#vg-note { color: #9ca3af; font-size: 12.5px; text-align: center; margin-top: 4px; }
footer { display: none !important; }

.vg-result { border: 1px solid #e5e7eb; border-radius: 16px; background: #fff; padding: 20px 22px; }
.vg-verdict { font-size: 22px; font-weight: 650; letter-spacing: -0.01em; }
.vg-real { color: #047857; } .vg-fake { color: #b91c1c; } .vg-uncertain { color: #b45309; }
.vg-sub { color: #6b7280; font-size: 13px; margin-top: 2px; }
.vg-meter { position: relative; height: 6px; border-radius: 3px; margin: 18px 0 6px;
            background: linear-gradient(90deg, #d1fae5, #f3f4f6 50%, #fee2e2); }
.vg-meter .dot { position: absolute; top: -4px; width: 14px; height: 14px; border-radius: 50%;
                 background: #111827; border: 2px solid #fff; box-shadow: 0 0 0 1px #d1d5db; transform: translateX(-50%); }
.vg-meter .mid { position: absolute; left: 50%; top: -3px; width: 1px; height: 12px; background: #9ca3af; }
.vg-scale { display: flex; justify-content: space-between; color: #9ca3af; font-size: 12px; }
.vg-row { display: grid; grid-template-columns: 104px minmax(60px, 1fr) auto; align-items: center; gap: 14px; padding: 10px 0; }
.vg-row + .vg-row { border-top: 1px solid #f3f4f6; }
.vg-row .vg-meter { margin: 0; }
.vg-name { font-weight: 550; font-size: 14px; }
.vg-pill { justify-self: end; font-size: 13px; font-weight: 550; padding: 3px 10px; border-radius: 999px; }
.vg-pill.vg-real { background: #ecfdf5; } .vg-pill.vg-fake { background: #fef2f2; } .vg-pill.vg-uncertain { background: #fffbeb; }
.vg-notice { margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: #fffbeb;
             border: 1px solid #fde68a; color: #92400e; font-size: 13px; line-height: 1.4; }
.vg-msg { color: #6b7280; font-size: 14px; }
@media (max-width: 480px) {
  .gradio-container { padding-top: 24px !important; }
  #vg-model label { font-size: 13px; white-space: nowrap; }
  .vg-row { grid-template-columns: 92px minmax(50px, 1fr) auto; gap: 10px; }
}
"""

LABEL = {"real": "Real voice", "fake": "AI-generated", "uncertain": "Unsure"}


def _position(score: float, threshold: float) -> float:
    """Where the marker sits on the real→AI bar (the threshold is the middle). Display only."""
    return 100 / (1 + math.exp(-(score - threshold) / 3))


def _meter(p) -> str:
    return (f'<div class="vg-meter"><div class="mid"></div>'
            f'<div class="dot" style="left:{_position(p.score, p.threshold):.1f}%"></div></div>')


def _single(p, a) -> str:
    notice = (f'<div class="vg-notice">{html.escape(p.notice)}</div>'
              if getattr(p, "notice", None) else "")
    return (f'<div class="vg-result"><div class="vg-verdict vg-{p.decision}">{LABEL[p.decision]}</div>'
            f'<div class="vg-sub">{UI_MODELS[p.model_id]} model · {a.duration_s:.1f} s clip</div>'
            f'{_meter(p)}<div class="vg-scale"><span>Real</span><span>AI</span></div>{notice}</div>')


def _compare(preds) -> str:
    rows = "".join(
        f'<div class="vg-row"><div class="vg-name">{UI_MODELS[p.model_id]}</div>{_meter(p)}'
        f'<div class="vg-pill vg-{p.decision}">{LABEL[p.decision]}</div></div>'
        for p in preds)
    has_uncertain = any(p.decision == "uncertain" for p in preds)
    notice = ('<div class="vg-notice">One or more models returned a borderline score near the '
              'decision threshold; treat uncertain results with caution and verify independently.</div>'
              if has_uncertain else "")
    return f'<div class="vg-result">{rows}{notice}</div>'


def _message(text: str) -> str:
    return f'<div class="vg-result vg-msg">{html.escape(text)}</div>'


def build_ui(det: Detector) -> gr.Blocks:
    models = [m for m in UI_MODELS if m in det.heads]
    choices = [(UI_MODELS[m], m) for m in models] + [("Compare", COMPARE)]
    default = det.default_model if det.default_model in models else models[0]

    def run(path, mid):
        if path is None:
            return _message("Add a clip first.")
        try:
            a = det.analyze_file(path, models if mid == COMPARE else [mid])
        except ValueError as e:
            return _message(str(e).capitalize() + ".")
        return _compare(a.predictions) if mid == COMPARE else _single(a.predictions[0], a)

    with gr.Blocks(title="VoiceGuard") as demo:
        gr.HTML("<h1>VoiceGuard</h1><p>Real voice or AI-generated?</p>", elem_id="vg-head")
        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", show_label=False, elem_id="vg-audio")
        model = gr.Radio(choices, value=default, show_label=False, elem_id="vg-model")
        btn = gr.Button("Check", variant="primary", elem_id="vg-check")
        result = gr.HTML(elem_id="vg-result")
        gr.HTML("Research prototype · results can be wrong · audio is not stored", elem_id="vg-note")
        btn.click(run, inputs=[audio, model], outputs=[result])
    return demo
