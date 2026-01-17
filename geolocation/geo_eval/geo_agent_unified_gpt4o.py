# -*- coding: utf-8 -*-
"""
Unified Geo-Location Evaluation Script
- One script for 3 settings: --mode single / panorama / embodied
- Key requirement: prompts differ by mode (only adds a MODE line), JSON output schema unchanged.
- Fix: EmbodiedCamera.capture() left-right mirroring corrected (theta = arctan2(x, z)).

Usage examples:
1) Single fixed view:
   python geo_agent_unified.py --image "G:\geobench\images\panorama_0350.jpg" --mode single --max_steps 1 --api_key "YOUR_KEY"

2) Panorama (send full panorama; resize to save tokens):
   python geo_agent_unified.py --image "G:\geobench\images\panorama_0350.jpg" --mode panorama --max_steps 1 --panorama_scale --api_key "YOUR_KEY"

3) Embodied multi-step:
   python geo_agent_unified.py --image "/home/xkw/wt/streetView/dataset/image/0000/panorama.jpg" --mode embodied --max_steps 15 --api_key "sk-um3umCvpyFUgSQJ6ppc7i3lPO07jpkPgq7ASslEtmY8eiclHY" --save_images "true"
"""

import os
import cv2
import numpy as np
import base64
import json
import re
import datetime
import math
import argparse
from PIL import Image
from io import BytesIO
import openai

# =============================================================================
# Global Config
# =============================================================================
TEMP = 0.1
MAXTOK = 4096

# Panorama: limit long side to reduce tokens
PANORAMA_MAX_LONG_SIDE = 1800

# JPEG quality
JPEG_QUALITY_SEND = 92
JPEG_QUALITY_SAVE = 95


# =============================================================================
# Utils
# =============================================================================
def resize_keep_ratio_cv2(img_bgr: np.ndarray, max_long_side: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return img_bgr
    scale = max_long_side / float(long_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

def panorama_crop_zoom(pano_bgr: np.ndarray, yaw: float, pitch: float, zoom: float) -> np.ndarray:
    """
    Panorama zoom that actually changes pixels:
    - yaw/pitch choose crop center
    - zoom controls crop window size (bigger zoom => smaller window => magnified)
    - horizontal wrap-around supported
    """
    zoom = float(np.clip(zoom, 1.0, 5.0))
    h, w = pano_bgr.shape[:2]

    # map yaw [0,360) -> x [0,w)
    yaw = yaw % 360.0
    x_center = (yaw / 360.0) * w

    # map pitch [-90,90] -> y [0,h], pitch>0 looks up => smaller y
    pitch = float(np.clip(pitch, -85.0, 85.0))
    y_center = (0.5 - pitch / 180.0) * h

    crop_w = max(64, int(round(w / zoom)))
    crop_h = max(64, int(round(h / zoom)))

    x0 = int(round(x_center - crop_w / 2))
    x1 = x0 + crop_w

    y0 = int(round(y_center - crop_h / 2))
    y1 = y0 + crop_h
    y0 = max(0, y0)
    y1 = min(h, y1)

    # horizontal wrap crop
    def wrap_slice(img, x0_, x1_):
        if x0_ >= 0 and x1_ <= w:
            return img[:, x0_:x1_]
        # wrap
        x0_mod = x0_ % w
        x1_mod = x1_ % w
        if x0_mod < x1_mod:
            return img[:, x0_mod:x1_mod]
        else:
            left = img[:, x0_mod:w]
            right = img[:, 0:x1_mod]
            return np.concatenate([left, right], axis=1)

    pano_strip = pano_bgr[y0:y1, :]
    crop = wrap_slice(pano_strip, x0, x1)

    # resize back to original pano size so the model sees "same canvas but zoomed"
    crop_resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    return crop_resized

def img_to_b64(cv2_img_bgr: np.ndarray, quality: int = JPEG_QUALITY_SEND) -> str:
    img = Image.fromarray(cv2.cvtColor(cv2_img_bgr, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_json(text: str) -> dict:
    try:
        text = re.sub(r"^```\w*\n", "", text).replace("\n```", "").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {}
    except Exception as e:
        print(f"⚠️ JSON Parse Error: {e}")
        return {}


# =============================================================================
# Camera (with MIRROR FIX)
# =============================================================================
class EmbodiedCamera:
    def __init__(self, panorama_path, base_fov=90, output_size=(512, 512)):
        self.panorama = cv2.imread(panorama_path)
        if self.panorama is None:
            raise ValueError(f"❌ 无法读取: {panorama_path}")
        self.h_pan, self.w_pan = self.panorama.shape[:2]
        self.base_fov = base_fov
        self.w_out, self.h_out = output_size
        self.f_base_numerator = self.w_out / 2.0

    def capture(self, yaw, pitch, zoom_factor=1.0):
        """
        Convert panorama -> perspective view.
        FIX: theta uses arctan2(x, z) to avoid left-right mirroring.
        """
        zoom_factor = np.clip(zoom_factor, 1.0, 5.0)
        pitch = np.clip(pitch, -60, 60)

        tan_half = np.tan(np.radians(self.base_fov) / 2.0)
        f_current = (self.f_base_numerator / tan_half) * zoom_factor

        K_inv = np.linalg.inv(np.array([
            [f_current, 0, self.w_out / 2],
            [0, f_current, self.h_out / 2],
            [0, 0, 1]
        ], dtype=np.float64))

        yaw = yaw % 360
        y_rad, p_rad = np.radians(yaw), np.radians(-pitch)

        R_yaw = np.array([
            [np.cos(y_rad), 0, -np.sin(y_rad)],
            [0, 1, 0],
            [np.sin(y_rad), 0, np.cos(y_rad)]
        ], dtype=np.float64)

        R_pitch = np.array([
            [1, 0, 0],
            [0, np.cos(-p_rad), -np.sin(-p_rad)],
            [0, np.sin(-p_rad), np.cos(-p_rad)]
        ], dtype=np.float64)

        R = R_yaw @ R_pitch

        u, v = np.meshgrid(np.arange(self.w_out), np.arange(self.h_out))
        xyz = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3).T.astype(np.float64)

        x, y, z = R @ (K_inv @ xyz)

        # ---- FIX HERE (remove negative sign that causes mirroring) ----
        theta = np.arctan2(x, z)
        phi = np.arctan2(y, np.sqrt(x ** 2 + z ** 2))

        map_x = ((theta / (2 * np.pi) + 0.5) * self.w_pan).astype(np.float32).reshape(self.h_out, self.w_out)
        map_y = ((phi / np.pi + 0.5) * self.h_pan).astype(np.float32).reshape(self.h_out, self.w_out)

        return cv2.remap(self.panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


# =============================================================================
# State Manager (same as yours)
# =============================================================================
class AgentStateManager:
    def __init__(self, base_fov=90):
        self.yaw = 0.0
        self.pitch = 0.0
        self.zoom = 1.0
        self.base_fov = base_fov
        self.trajectory = []

    def _angular_dist(self, y1, p1, y2, p2):
        dy = abs(y1 - y2)
        dy = min(dy, 360 - dy)
        dp = abs(p1 - p2)
        return math.sqrt(dy ** 2 + dp ** 2)

    def propose_pose(self, d_yaw, d_pitch, new_zoom):
        proposed_yaw = (self.yaw + d_yaw) % 360
        proposed_pitch = np.clip(self.pitch + d_pitch, -60, 60)
        proposed_zoom = np.clip(new_zoom, 1.0, 5.0)

        overlap_thresh = (self.base_fov / proposed_zoom) * 0.5
        is_duplicate = False

        for node in self.trajectory:
            dist = self._angular_dist(proposed_yaw, proposed_pitch, node['yaw'], node['pitch'])
            if dist < overlap_thresh and proposed_zoom <= (node['zoom'] + 0.5):
                is_duplicate = True
                break

        if is_duplicate:
            print(f"⚠️ View Conflict. Auto-adjusting view (+45°)...")
            adjusted_yaw = (proposed_yaw + 45.0) % 360
            return adjusted_yaw, proposed_pitch, proposed_zoom, True

        return proposed_yaw, proposed_pitch, proposed_zoom, False

    def commit_step(self, step, yaw, pitch, zoom, observation, json_output, img_file):
        self.yaw = yaw
        self.pitch = pitch
        self.zoom = zoom
        record = {
            "step": step,
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "zoom": round(zoom, 1),
            "observation": observation,
            "full_json": json_output,
            "image_file": img_file
        }
        self.trajectory.append(record)
        return record

    def get_visited_graph_text(self):
        if not self.trajectory:
            return "No locations visited yet."
        txt = ""
        for t in self.trajectory[-3:]:
            obs_summary = "Observed..."
            if isinstance(t['full_json'], dict):
                struct_obs = t['full_json'].get('structured_observation', {})
                if isinstance(struct_obs, dict):
                    keys = list(struct_obs.keys())
                    vals = [str(struct_obs[k])[:30] for k in keys[:2]]
                    obs_summary = "; ".join(vals)
            txt += f"- [Step {t['step']}] Yaw:{t['yaw']}° -> {obs_summary}...\n"
        return txt


# =============================================================================
# Prompt Bank (5 categories unchanged; enriched system prompt)
# =============================================================================
def get_system_prompt(mode: str) -> str:
    """
    Enriched prompt while keeping your 5-category framework:
    Architecture / Signage / Vegetation / Appearance / Infrastructure
    Only adds a MODE line per setting (per your requirement).
    """
    base = """You are an Expert Geographic Location Analyst (Embodied Agent).
Your mission is to determine the precise location (Country, City, Street, GPS) of a panorama.

# CORE OBJECTIVE
- Produce a grounded, evidence-based location hypothesis (Country/City/Street-or-area/GPS).
- Improve the hypothesis step-by-step as new views (or new attention intentions) appear.

# CRITICAL REASONING PRINCIPLES (MUST FOLLOW)
1) Multi-evidence integration (avoid single-evidence bias)
   - NEVER decide based on only one clue (e.g., a single billboard word).
   - Require at least 2-3 independent cues before high confidence.

2) No hallucination / no invisible details
   - Do NOT fabricate text, flags, plate numbers, or landmarks.
   - If something is not readable/visible, explicitly say:
     "No readable text", "Plate format unclear", "Limited vegetation info".

3) Progressive refinement (avoid first-impression bias)
   - Start with a coarse region guess if needed, then refine.
   - Update hypothesis when new evidence contradicts the old one.

4) Specific, not generic
   - Replace vague phrases ("modern buildings") with concrete descriptors.

5) Consistency check
   - Ensure climate/vegetation/architecture/traffic rules do not contradict the predicted country.
   - If contradictions exist, lower confidence and explain why.

# THE 5-CATEGORY VISUAL CLUE FRAMEWORK (STRICT)
You MUST organize visual evidence into exactly these 5 categories:
1. Architecture: building types, materials, height, roof type, façade patterns, age cues.
2. Signage: ALL readable text, scripts/languages, road signs, shop names, phone codes, domain suffixes (.fr/.de), brand hints.
3. Vegetation: tree types, density, grass, aridity, seasonal cues; infer climate zone carefully.
4. Appearance: clothing styles / demographics in aggregate only; do not infer sensitive attributes.
5. Infrastructure: driving side, lane markings, curb style, poles/insulators, sidewalk design, guardrails, traffic lights, plate color/shape (no numbers).

# EVIDENCE RELIABILITY (MANDATORY)
For each step:
- Identify the strongest clue AND why it is reliable.
- Mention at least one uncertainty source (blur/occlusion/generic features).

# MANDATORY PREDICTION POLICY
- NO "UNKNOWN" answers: You MUST provide your best guess for Country, City, and Street in every step, even if confidence is low.
- Speculate intelligently using environmental clues, but never invent invisible details.
- Always estimate a specific GPS coordinate consistent with your City/Street guess.

# STRATEGIC ZOOMING / ATTENTION PROTOCOL
- Only zoom/move (yaw / pitch) when targeting concrete verification
  • read a street sign or shop name
  • confirm language script or signage style
  • check driving side via lane markings, stop lines, or curb layout
  • inspect overhead infrastructure (wires, streetlight heads, gantries)
  • inspect rooflines / skyline for architectural style and density
- Only zoom when the target evidence is present but not clearly readable at the current view.
- Zoom is for resolving ambiguity, not for exploration.
- If the view cannot actually change (single/panorama mode), still state where (including pitch up/down) you would attend and why, then 

# STOPPING RULE
- Stop when the confidence is greater than or equal to 0.9 AND at least 2 independent high-quality evidences agree.
"""

    if mode == "embodied":
        return base + "\n# MODE\nYou CAN move yaw/pitch and set zoom. Use next_action to explore for verification.\n"
    if mode == "single":
        return base + "\n# MODE\nYou are given ONE fixed single view. You cannot change viewpoint; next_action is an intention only.\n"
    if mode == "panorama":
        return base + "\n# MODE\nYou are given ONE full panorama image. You cannot change viewpoint; next_action is an intention only.\n"

    raise ValueError(f"Unknown mode: {mode}")


# def get_current_view_text(mode: str, step: int, yaw: float, pitch: float, zoom: float) -> str:
#     # Keep your format nearly unchanged; only a small semantic hint by mode.
#     if mode == "embodied":
#         return (f"CURRENT VIEW (Step {step}, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x): \n"
#                 f"If Zoom > 1.0, focus on the details you wanted to see (text, pole structure, etc.). "
#                 f"Provide a specific location guess.")
#     if mode == "single":
#         return (f"CURRENT VIEW (Step {step}, Fixed Single View, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x): \n"
#                 f"This is a fixed single view. If Zoom > 1.0, reason about details you would inspect. "
#                 f"Provide a specific location guess.")
#     if mode == "panorama":
#         return (f"CURRENT VIEW (Step {step}, Panorama View, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x): \n"
#                 f"This is a full panorama. If Zoom > 1.0, reason about which region/detail you would inspect more closely. "
#                 f"Provide a specific location guess.")
#     raise ValueError(f"Unknown mode: {mode}")
def get_current_view_text(mode: str, step: int, yaw: float, pitch: float, zoom: float) -> str:
    if mode == "embodied":
        return (
            f"CURRENT VIEW (Step {step}, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x):\n"
            f"Use yaw/pitch to explain what evidence you are attempting to verify at this view. "
            f"If Zoom > 1.0, it MUST be because the target evidence is visible but not clearly readable, "
            f"and you should state what ambiguity the zoom resolves (e.g., text clarity, marking shape). "
            f"Provide a specific location guess."
        )

    if mode == "single":
        return (
            f"CURRENT VIEW (Step {step}, Fixed Single View, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x):\n"
            f"This is a fixed single view. Explain what evidence you would verify at this yaw/pitch. "
            f"If Zoom > 1.0, treat it as a clarity aid for visible-but-unclear details, not exploration. "
            f"Provide a specific location guess."
        )

    if mode == "panorama":
        return (
            f"CURRENT VIEW (Step {step}, Panorama View, Yaw {yaw}°, Pitch {pitch}°, Zoom {zoom}x):\n"
            f"This is a full panorama. Explain which region (including pitch up/down) you would attend to "
            f"for concrete verification. "
            f"If Zoom > 1.0, justify it by insufficient visual clarity of the target evidence. "
            f"Provide a specific location guess."
        )

    raise ValueError(f"Unknown mode: {mode}")

def get_required_json_block() -> str:
    # Your JSON schema unchanged
    return """{
    "structured_observation": {
        "1_architecture": "...",
        "2_signage": "...",
        "3_vegetation": "...",
        "4_appearance": "...",
        "5_infrastructure": "..."
    },

    "evidence_evaluation": {
        "strongest_clue": "What is the most undeniable evidence?",
        "zoom_utility": "If zoomed in, did it help? (e.g., 'Yes, read the street name' or 'No, still blurry')"
    },

    "hypothesis_update": {
        "country": "Specific Country (Required)",
        "city": "Specific City (Required - Guess if unsure)",
        "street": "Specific Street (Required - Describe road if name unknown)",
        "gps": [lat, lng],
        "reasoning": "Why this specific guess?",
        "overall_confidence": 0.0-1.0
    },

    "next_action": {
        "reasoning": "Explain EXACTLY why you are moving/zooming. (e.g., 'Zooming in 3x to read the blue sign on the shop')",
        "delta_yaw": float,
        "delta_pitch": float,
        "set_zoom": float (Set > 1.0 to see details clearer),
        "stop": bool
    }
}"""



def get_image_for_mode(mode: str, camera: EmbodiedCamera, state: AgentStateManager, panorama_send_scale: bool) -> np.ndarray:
    """
    embodied: perspective from current yaw/pitch/zoom (real zoom)
    single:   fixed yaw/pitch but real zoom via capture(0,0,zoom)
    panorama: full panorama canvas, but real zoom via crop+resize (uses yaw/pitch/zoom)
    """
    if mode == "embodied":
        return camera.capture(state.yaw, state.pitch, state.zoom)

    if mode == "single":
        # ✅ REAL zoom now works
        return camera.capture(0.0, 0.0, state.zoom)

    if mode == "panorama":
        pano = camera.panorama.copy()
        if panorama_send_scale:
            pano = resize_keep_ratio_cv2(pano, PANORAMA_MAX_LONG_SIDE)
        # ✅ REAL zoom + pan within panorama canvas
        return panorama_crop_zoom(pano, state.yaw, state.pitch, state.zoom)

    raise ValueError(f"Unknown mode: {mode}")

# =============================================================================
# Main Agent Loop
# =============================================================================
# def run_agent_unified(
#     mode: str,
#     camera: EmbodiedCamera,
#     save_dir: str,
#     max_steps: int = 12,
#     panorama_send_scale: bool = True,
#     model_name: str = "gpt-4o"
# ):
#     os.makedirs(save_dir, exist_ok=True)
#     print(f"\n🚀 Agent Started | mode={mode}\n📂 Saving to: {save_dir}")

#     state = AgentStateManager(base_fov=camera.base_fov)

#     hypothesis = {
#         "country": "Unknown",
#         "city": "Unknown",
#         "street": "Unknown",
#         "gps": [0, 0],
#         "overall_confidence": 0.0
#     }

#     json_path = os.path.join(save_dir, "trajectory_results.json")

#     # initial image
#     current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)
#     previous_img_b64 = None

#     system_instruction = get_system_prompt(mode)

#     for step in range(1, max_steps + 1):
#         # save step image
#         img_name = f"step_{step:02d}_y{int(state.yaw)}_p{int(state.pitch)}_z{state.zoom:.1f}.jpg"
#         img_save_path = os.path.join(save_dir, img_name)
#         cv2.imwrite(img_save_path, current_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY_SAVE])

#         current_b64 = img_to_b64(current_img, quality=JPEG_QUALITY_SEND)

#         visited_text = state.get_visited_graph_text()
#         messages = [{"role": "system", "content": system_instruction}]

#         if previous_img_b64 is not None and state.trajectory:
#             prev_yaw = state.trajectory[-1]['yaw']
#             messages.append({
#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": f"PREVIOUS VIEW (Step {step-1}, Yaw {prev_yaw}°): Check for continuity."},
#                     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{previous_img_b64}"}}
#                 ]
#             })

#         messages.append({
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": get_current_view_text(mode, step, state.yaw, state.pitch, state.zoom)},
#                 {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{current_b64}"}}
#             ]
#         })

#         prompt_text = f"""
#         [Context History]:
#         {visited_text}

#         [Current Best Hypothesis]:
#         {json.dumps(hypothesis, ensure_ascii=False)}

#         [Task]:
#         Analyze the view. You MUST update the hypothesis with a specific location.

#         REQUIRED JSON OUTPUT FORMAT:
#         {get_required_json_block()}
#         """
#         messages.append({"role": "user", "content": prompt_text})

#         # API call
#         try:
#             print(f"\n🧠 Step {step} Thinking... (mode={mode}, yaw={state.yaw:.0f}, zoom={state.zoom}x)")
#             resp = openai.ChatCompletion.create(
#                 model=model_name,
#                 messages=messages,
#                 max_tokens=MAXTOK,
#                 temperature=TEMP
#             )
#             res_json = extract_json(resp["choices"][0]["message"]["content"])
#         except Exception as e:
#             print(f"❌ API Error: {e}")
#             break

#         # parse outputs
#         obs_struct = res_json.get("structured_observation", {})
#         hyp_update = res_json.get("hypothesis_update", {})
#         evidence = res_json.get("evidence_evaluation", {})
#         act = res_json.get("next_action", {})

#         print(f"\n👁️ Observation:")
#         if isinstance(obs_struct, dict):
#             for k, v in obs_struct.items():
#                 print(f"  - {k}: {str(v)[:80]}...")

#         print(f"🔍 Clue: {evidence.get('strongest_clue')}")
#         if state.zoom > 1.0:
#             print(f"🔭 Zoom Result: {evidence.get('zoom_utility')}")

#         if hyp_update:
#             hypothesis = hyp_update

#         print(f"🌍 Guess: {hypothesis.get('country')} / {hypothesis.get('city')} / {hypothesis.get('street')}")
#         print(f"📍 GPS: {hypothesis.get('gps')} (Conf: {hypothesis.get('overall_confidence')})")

#         # commit trajectory
#         state.commit_step(step, state.yaw, state.pitch, state.zoom, obs_struct, res_json, img_name)
#         with open(json_path, "w", encoding="utf-8") as f:
#             json.dump(state.trajectory, f, indent=2, ensure_ascii=False)

#         # stopping condition
#         if act.get("stop", False) or hypothesis.get("overall_confidence", 0) > 0.95:
#             print("✅ Mission Complete.")
#             break

#         previous_img_b64 = current_b64

#         # action execution
#         d_y = float(act.get("delta_yaw", 0))
#         d_p = float(act.get("delta_pitch", 0))
#         n_z = float(act.get("set_zoom", 1.0))
#         print(f"👉 Action: {act.get('reasoning')} -> set_zoom: {n_z}x")

    
#         if mode == "embodied":
#             next_yaw, next_pitch, next_zoom, adjusted = state.propose_pose(d_y, d_p, n_z)
#             if adjusted:
#                 print(f"🔄 Auto-adjusted Yaw to {next_yaw:.1f}°")
#             state.yaw, state.pitch, state.zoom = next_yaw, next_pitch, next_zoom

#         elif mode == "single":
#             # ✅ single: fixed viewpoint, but zoom is real
#             state.yaw, state.pitch = 0.0, 0.0
#             state.zoom = float(np.clip(n_z, 1.0, 5.0))

#         elif mode == "panorama":
#             # ✅ panorama: allow panning inside panorama + real zoom via crop
#             state.yaw = (state.yaw + d_y) % 360.0
#             state.pitch = float(np.clip(state.pitch + d_p, -60.0, 60.0))
#             state.zoom = float(np.clip(n_z, 1.0, 5.0))

#         current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)

#     print(f"\n💾 Result saved to: {json_path}")
#     return state.trajectory
# def run_agent_unified(
#     mode: str,
#     camera: EmbodiedCamera,
#     save_dir: str,
#     max_steps: int = 12,
#     panorama_send_scale: bool = True,
#     model_name: str = "gpt-4o",
#     save_images: bool = False,              # ✅ 新增：默认不保存图片
#     save_traj_each_step: bool = False       # ✅ 新增：默认不每步写轨迹
# ):
#     os.makedirs(save_dir, exist_ok=True)
#     print(f"\n🚀 Agent Started | mode={mode}\n📂 Saving to: {save_dir}")

#     state = AgentStateManager(base_fov=camera.base_fov)

#     hypothesis = {
#         "country": "Unknown",
#         "city": "Unknown",
#         "street": "Unknown",
#         "gps": [0, 0],
#         "overall_confidence": 0.0
#     }

#     json_path = os.path.join(save_dir, "trajectory_results.json")

#     # initial image
#     current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)
#     previous_img_b64 = None

#     system_instruction = get_system_prompt(mode)

#     for step in range(1, max_steps + 1):
#         # ✅ 不保存 step 图片（除非你显式开启 save_images）
#         img_name = None
#         if save_images:
#             img_name = f"step_{step:02d}_y{int(state.yaw)}_p{int(state.pitch)}_z{state.zoom:.1f}.jpg"
#             img_save_path = os.path.join(save_dir, img_name)
#             cv2.imwrite(img_save_path, current_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY_SAVE])

#         current_b64 = img_to_b64(current_img, quality=JPEG_QUALITY_SEND)

#         visited_text = state.get_visited_graph_text()
#         messages = [{"role": "system", "content": system_instruction}]

#         if previous_img_b64 is not None and state.trajectory:
#             prev_yaw = state.trajectory[-1]['yaw']
#             messages.append({
#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": f"PREVIOUS VIEW (Step {step-1}, Yaw {prev_yaw}°): Check for continuity."},
#                     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{previous_img_b64}"}}
#                 ]
#             })

#         messages.append({
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": get_current_view_text(mode, step, state.yaw, state.pitch, state.zoom)},
#                 {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{current_b64}"}}
#             ]
#         })

#         prompt_text = f"""
#         [Context History]:
#         {visited_text}

#         [Current Best Hypothesis]:
#         {json.dumps(hypothesis, ensure_ascii=False)}

#         [Task]:
#         Analyze the view. You MUST update the hypothesis with a specific location.

#         REQUIRED JSON OUTPUT FORMAT:
#         {get_required_json_block()}
#         """
#         messages.append({"role": "user", "content": prompt_text})

#         # API call
#         try:
#             print(f"\n🧠 Step {step} Thinking... (mode={mode}, yaw={state.yaw:.0f}, zoom={state.zoom}x)")
#             resp = openai.ChatCompletion.create(
#                 model=model_name,
#                 messages=messages,
#                 max_tokens=MAXTOK,
#                 temperature=TEMP
#             )
#             res_json = extract_json(resp["choices"][0]["message"]["content"])
#         except Exception as e:
#             print(f"❌ API Error: {e}")
#             break

#         # parse outputs
#         obs_struct = res_json.get("structured_observation", {})
#         hyp_update = res_json.get("hypothesis_update", {})
#         evidence = res_json.get("evidence_evaluation", {})
#         act = res_json.get("next_action", {})

#         # 更新假设
#         if hyp_update:
#             hypothesis = hyp_update

#         # 记录轨迹（image_file 仍保留，但默认 None）
#         state.commit_step(step, state.yaw, state.pitch, state.zoom, obs_struct, res_json, img_name)

#         # ✅ 轨迹文件默认不每步写，结束再写一次（更快）
#         if save_traj_each_step:
#             with open(json_path, "w", encoding="utf-8") as f:
#                 json.dump(state.trajectory, f, indent=2, ensure_ascii=False)

#         # stopping condition（你现在说要统一 15 steps 做对齐对比实验）
#         # 所以这里建议禁用 early stop。若你未来想恢复，改回你的逻辑即可。
#         # if act.get("stop", False) or hypothesis.get("overall_confidence", 0) > 0.95:
#         #     print("✅ Mission Complete.")
#         #     break

#         previous_img_b64 = current_b64

#         # action execution
#         d_y = float(act.get("delta_yaw", 0))
#         d_p = float(act.get("delta_pitch", 0))
#         n_z = float(act.get("set_zoom", 1.0))

#         if mode == "embodied":
#             next_yaw, next_pitch, next_zoom, adjusted = state.propose_pose(d_y, d_p, n_z)
#             if adjusted:
#                 print(f"🔄 Auto-adjusted Yaw to {next_yaw:.1f}°")
#             state.yaw, state.pitch, state.zoom = next_yaw, next_pitch, next_zoom

#         elif mode == "single":
#             state.yaw, state.pitch = 0.0, 0.0
#             state.zoom = float(np.clip(n_z, 1.0, 5.0))

#         elif mode == "panorama":
#             state.yaw = (state.yaw + d_y) % 360.0
#             state.pitch = float(np.clip(state.pitch + d_p, -60.0, 60.0))
#             state.zoom = float(np.clip(n_z, 1.0, 5.0))

#         current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)

#     # ✅ 结束后一次性写完整轨迹（默认）
#     with open(json_path, "w", encoding="utf-8") as f:
#         json.dump(state.trajectory, f, indent=2, ensure_ascii=False)

#     print(f"\n💾 Trajectory saved to: {json_path}")
#     return state.trajectory


def run_agent_unified(
    mode: str,
    camera: EmbodiedCamera,
    save_dir: str,
    max_steps: int = 12,
    panorama_send_scale: bool = True,
    model_name: str = "gpt-4o",
    save_images: bool = False,         # 控制是否保存每一步的图片
    save_traj_each_step: bool = False,  # 控制是否每步都写入 JSON 文件
    early_stop: bool = False           # 控制是否允许提前停止
):
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n🚀 Agent Started | mode={mode} | save_images={save_images}")
    print(f"📂 Save Directory: {save_dir}")

    state = AgentStateManager(base_fov=camera.base_fov)
    
    hypothesis = {
        "country": "Unknown",
        "city": "Unknown",
        "street": "Unknown",
        "gps": [0, 0],
        "overall_confidence": 0.0
    }

    json_path = os.path.join(save_dir, "trajectory_results.json")
    system_instruction = get_system_prompt(mode)
    
    # 获取初始图像
    current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)
    previous_img_b64 = None

    for step in range(1, max_steps + 1):
        # --- 1. 处理图片保存 ---
        img_name = None
        if save_images:
            img_name = f"step_{step:02d}_y{int(state.yaw)}_p{int(state.pitch)}_z{state.zoom:.1f}.jpg"
            img_save_path = os.path.join(save_dir, img_name)
            cv2.imwrite(img_save_path, current_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY_SAVE])

        # 转换为推理用的 base64
        current_b64 = img_to_b64(current_img, quality=JPEG_QUALITY_SEND)

        # --- 2. 构建消息队列 ---
        messages = [{"role": "system", "content": system_instruction}]
        
        # 历史视觉回顾
        if previous_img_b64 is not None and state.trajectory:
            prev_yaw = state.trajectory[-1]['yaw']
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"PREVIOUS VIEW (Step {step-1}, Yaw {prev_yaw}°): Check for continuity."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{previous_img_b64}"}}
                ]
            })

        # 当前视图
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": get_current_view_text(mode, step, state.yaw, state.pitch, state.zoom)},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{current_b64}"}}
            ]
        })

        # 上下文与任务描述
        prompt_text = f"""
        [Context History]:
        {state.get_visited_graph_text()}

        [Current Best Hypothesis]:
        {json.dumps(hypothesis, ensure_ascii=False)}

        [Task]:
        Analyze the view. You MUST update the hypothesis with a specific location.

        REQUIRED JSON OUTPUT FORMAT:
        {get_required_json_block()}
        """
        messages.append({"role": "user", "content": prompt_text})

        # --- 3. 调用模型推理 ---
        try:
            print(f"\n🧠 Step {step} Thinking... ({mode}, yaw={state.yaw:.0f}°, pitch={state.pitch:.0f}°, {state.zoom}x)")
            resp = openai.ChatCompletion.create(
                model=model_name,
                messages=messages,
                max_tokens=MAXTOK,
                temperature=TEMP
            )
            res_json = extract_json(resp["choices"][0]["message"]["content"])
        except Exception as e:
            print(f"❌ API Error at step {step}: {e}")
            break

        # --- 4. 解析结果与状态更新 ---
        obs_struct = res_json.get("structured_observation", {})
        hyp_update = res_json.get("hypothesis_update", {})
        act = res_json.get("next_action", {})

        if hyp_update:
            hypothesis = hyp_update
        
        # 打印关键信息（可选，根据需求决定是否保留）
        print(f"🌍 Guess: {hypothesis.get('country')} | Conf: {hypothesis.get('overall_confidence')}")

        # 提交到轨迹管理器 (img_name 可能为 None)
        state.commit_step(step, state.yaw, state.pitch, state.zoom, obs_struct, res_json, img_name)

        # 策略性写入 JSON
        if save_traj_each_step:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(state.trajectory, f, indent=2, ensure_ascii=False)

        # --- 5. 停止条件判断 ---
        if early_stop:
            if act.get("stop", True) or hypothesis.get("overall_confidence", 0) > 0.9:
                print("✅ Mission Complete (Early Stop).")
                break

        # --- 6. 执行动作准备下一轮 ---
        previous_img_b64 = current_b64
        d_y = float(act.get("delta_yaw", 0))
        d_p = float(act.get("delta_pitch", 0))
        n_z = float(act.get("set_zoom", 1.0))

        if mode == "embodied":
            next_yaw, next_pitch, next_zoom, _ = state.propose_pose(d_y, d_p, n_z)
            state.yaw, state.pitch, state.zoom = next_yaw, next_pitch, next_zoom
        elif mode == "single":
            state.yaw, state.pitch = 0.0, 0.0
            state.zoom = float(np.clip(n_z, 1.0, 5.0))
        elif mode == "panorama":
            state.yaw = (state.yaw + d_y) % 360.0
            state.pitch = float(np.clip(state.pitch + d_p, -60.0, 60.0))
            state.zoom = float(np.clip(n_z, 1.0, 5.0))

        # 获取下一帧
        current_img = get_image_for_mode(mode, camera, state, panorama_send_scale)

    # --- 7. 最终保存轨迹 ---
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(state.trajectory, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Final trajectory saved to: {json_path}")
    return state.trajectory

# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to panorama image.")
    parser.add_argument("--mode", type=str, default="embodied", choices=["single", "panorama", "embodied"])
    parser.add_argument("--max_steps", type=int, default=12)
    parser.add_argument("--save_root", type=str, default="experiments_unified")
    parser.add_argument("--api_base", type=str, default="https://aicvw.com/v1")
    parser.add_argument("--api_key", type=str, default="sk-um3umCvpyFUgSQJ6ppc7i3lPO07jpkPgq7ASslEtmY8eiclH")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--save_images", type=str, default=False)
    parser.add_argument("--panorama_scale", action="store_true", help="Resize panorama before sending to reduce tokens.")
    args = parser.parse_args()

    openai.api_key = args.api_key or os.getenv("OPENAI_API_KEY", "")
    openai.api_base = args.api_base

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    cam = EmbodiedCamera(args.image)

    base_name = os.path.splitext(os.path.basename(args.image))[0]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_root, f"{base_name}_{args.mode}_{ts}")
    os.makedirs(save_dir, exist_ok=True)

    run_agent_unified(
        mode=args.mode,
        camera=cam,
        save_dir=save_dir,
        max_steps=args.max_steps,
        panorama_send_scale=args.panorama_scale,
        model_name=args.model,
        save_images = args.save_images
    )


if __name__ == "__main__":
    main()
