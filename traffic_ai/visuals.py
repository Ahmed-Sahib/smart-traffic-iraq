"""SVG intersection visualization using actual simulator snapshots.

The component renders vehicles supplied by the simulator. JavaScript interpolates
between successive snapshot positions; it never creates traffic or alters counts.
"""

from __future__ import annotations

import json
import math
from html import escape

DIRECTIONS = ("North", "East", "South", "West")
LIGHT_COLORS = {"green": "#36d5a5", "yellow": "#ffc45c", "red": "#ff697d"}
VEHICLE_COLORS = {"car": "#73aaff", "motorcycle": "#e2cbff", "bus": "#f6bf66", "truck": "#62cdb9"}


def _number(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _parts(snapshot: dict) -> tuple[dict, dict, float, str, str]:
    signal = snapshot.get("signal", {})
    colors = signal.get("colors", snapshot.get("signals", snapshot.get("colors", {})))
    queues = snapshot.get("queues", {})
    remaining = _number(signal.get("remaining", snapshot.get("phase_remaining", 0)))
    stage = str(signal.get("stage", snapshot.get("stage", "green")))
    phase = str(signal.get("phase", snapshot.get("phase", "NS")))
    return colors, queues, remaining, stage, phase


def render_signal_cards(snapshot: dict) -> str:
    colors, queues, remaining, stage, _ = _parts(snapshot)
    cards = []
    for direction in DIRECTIONS:
        color = str(colors.get(direction, "red")).lower()
        if color not in LIGHT_COLORS:
            color = "red"
        count = max(0, int(_number(queues.get(direction))))
        timer = f"{remaining:.0f}s" if color != "red" or stage == "all_red" else "Waiting"
        left_label = f"Queue <b>{count}</b>" if snapshot.get("show_queues", True) else "Advisory signal"
        cards.append(
            '<div class="signal-card"><div class="signal-card-top">'
            f'<span class="signal-direction">{direction}</span>'
            f'<span class="signal-light" style="color:{LIGHT_COLORS[color]}"><i></i>{color}</span>'
            '</div><div class="signal-card-bottom">'
            f'<span>{left_label}</span><span>{escape(timer)}</span></div></div>'
        )
    return '<div class="signal-grid">' + "".join(cards) + "</div>"


def _vehicle_position(vehicle: dict, queues: dict) -> tuple[float, float, int] | None:
    approach = str(vehicle.get("approach", ""))
    if approach not in DIRECTIONS:
        return None
    state = str(vehicle.get("state", "queued"))
    progress = min(1.0, max(0.0, _number(vehicle.get("progress"))))
    queue_index = max(0, int(_number(vehicle.get("queue_index"))))
    # Six visible queue slots fit on the shortest approaches; the badge always
    # reports the complete queue, including vehicles beyond the viewport.
    if state == "queued" and queue_index >= 6:
        return None
    stop = {"North": (455, 172), "East": (648, 275), "South": (545, 468), "West": (352, 365)}
    entry = {"North": (455, -24), "East": (1024, 275), "South": (545, 664), "West": (-24, 365)}
    exit_points = {"North": (455, 664), "East": (-24, 275), "South": (545, -24), "West": (1024, 365)}
    movement = {"North": (0, 1), "East": (-1, 0), "South": (0, -1), "West": (1, 0)}
    rotations = {"North": 90, "East": 180, "South": 270, "West": 0}
    sx, sy = stop[approach]
    dx, dy = movement[approach]
    if state == "queued":
        x, y = sx - dx * queue_index * 30, sy - dy * queue_index * 30
    elif state == "exiting":
        ex, ey = exit_points[approach]
        x, y = sx + (ex - sx) * progress, sy + (ey - sy) * progress
    else:
        # Position approaching vehicles behind the visible queue so that this
        # aggregate queue model remains legible even at high arrival rates.
        tail = min(6, max(0, int(_number(queues.get(approach))))) * 30
        sx, sy = sx - dx * tail, sy - dy * tail
        ex, ey = entry[approach]
        x, y = ex + (sx - ex) * progress, ey + (sy - ey) * progress
    return x, y, rotations[approach]


def _traffic_light(direction: str, color: str, x: int, y: int, rotation: int = 0) -> str:
    lights = []
    for i, name in enumerate(("red", "yellow", "green")):
        fill = LIGHT_COLORS[name] if color == name else "#233349"
        glow = ' filter="url(#lightGlow)"' if color == name else ""
        lights.append(f'<circle cx="{12 + i * 18}" cy="13" r="5.5" fill="{fill}"{glow}/>')
    return (
        f'<g transform="translate({x} {y}) rotate({rotation} 30 13)">'
        f'<title>{escape(direction)} signal: {escape(color)}</title>'
        '<rect width="60" height="26" rx="8" fill="#07101d" stroke="#3b5068"/>'
        + "".join(lights) + "</g>"
    )


def render_intersection(snapshot: dict) -> str:
    """Return standalone HTML suitable for ``st.components.v1.html``.

    Use a height of 560–650 pixels. Supports the simulator's nested ``signal``
    contract and flat ``signals``/``phase_remaining`` aliases.
    """
    colors, queues, remaining, stage, phase = _parts(snapshot)
    elapsed = _number(snapshot.get("time", snapshot.get("elapsed", 0)))
    stage_labels = {"green": "Green phase", "yellow": "Yellow clearance", "all_red": "All-red clearance"}
    phase_label = {"NS": "NORTH / SOUTH", "EW": "EAST / WEST"}.get(phase, phase)
    state_label = stage_labels.get(stage, stage.replace("_", " ").title())
    signal = snapshot.get("signal", {})
    mode = str(signal.get("mode", snapshot.get("mode", "adaptive"))).upper()
    metadata = []
    vehicle_markup = []
    for vehicle in snapshot.get("vehicles", []):
        if not isinstance(vehicle, dict):
            continue
        pose = _vehicle_position(vehicle, queues)
        if pose is None:
            continue
        x, y, angle = pose
        vehicle_id = str(vehicle.get("id", len(metadata)))
        kind = str(vehicle.get("kind", "car"))
        color = VEHICLE_COLORS.get(kind, VEHICLE_COLORS["car"])
        length, width = {"car": (23, 12), "motorcycle": (15, 7), "bus": (30, 13), "truck": (28, 13)}.get(kind, (23, 12))
        node_id = f"vehicle-{len(metadata)}"
        metadata.append({"key": vehicle_id, "node": node_id, "x": round(x, 2), "y": round(y, 2), "angle": angle})
        vehicle_markup.append(
            f'<g id="{node_id}" transform="translate({x:.2f} {y:.2f}) rotate({angle})">'
            f'<title>{escape(kind.title())} {escape(vehicle_id)} — {escape(str(vehicle.get("approach", "")))}</title>'
            f'<rect x="{-length/2}" y="{-width/2}" width="{length}" height="{width}" rx="3" fill="{color}" stroke="#bce5ff55" stroke-width=".7"/>'
            f'<rect x="{length*.08}" y="{-width/2+1.5}" width="{length*.21}" height="{width-3}" rx="1" fill="#142a40"/>'
            f'<rect x="{-length*.30}" y="{-width/2+1.7}" width="{length*.17}" height="{width-3.4}" rx="1" fill="#142a40" opacity=".8"/>'
            f'<rect x="{length/2-2}" y="{-width/2+1}" width="1.7" height="2.3" fill="#edffd7"/>'
            f'<rect x="{length/2-2}" y="{width/2-3.3}" width="1.7" height="2.3" fill="#edffd7"/>'
            '</g>'
        )

    queue_badges = []
    badge_positions = {"North": (500, 35), "East": (916, 320), "South": (500, 606), "West": (85, 320)}
    for direction, (x, y) in badge_positions.items():
        count = max(0, int(_number(queues.get(direction))))
        badge_width = 76 if direction in ("North", "South") else 108
        queue_badges.append(
            f'<g transform="translate({x} {y})"><rect x="{-badge_width/2}" y="-18" width="{badge_width}" height="36" rx="18" fill="#14293b" stroke="#355069"/>'
            f'<text text-anchor="middle" y="4" font-size="10" fill="#d5e6f4">{direction.upper()} <tspan fill="#60dcc5" font-weight="700">{count}</tspan></text></g>'
        )
    lights = "".join([
        _traffic_light("North", str(colors.get("North", "red")), 370, 158),
        _traffic_light("East", str(colors.get("East", "red")), 627, 209, 90),
        _traffic_light("South", str(colors.get("South", "red")), 570, 455),
        _traffic_light("West", str(colors.get("West", "red")), 313, 405, 90),
    ])
    payload = json.dumps({"time": elapsed, "vehicles": metadata}, separators=(",", ":")).replace("<", "\\u003c")
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{{box-sizing:border-box}}html,body{{margin:0;background:#0d1b2b;color:#dceaf8;font-family:'Segoe UI',Arial,sans-serif}}body{{border:1px solid #263a50;border-radius:15px;overflow:hidden}}
.top{{padding:17px 21px 12px;display:flex;justify-content:space-between;gap:12px;align-items:center;border-bottom:1px solid #1d3248}}
.eyebrow{{font-size:9px;letter-spacing:.18em;color:#7895af;font-weight:700;margin-bottom:6px}}.title{{font-size:14px;font-weight:600}}
.pill{{background:#16322f;border:1px solid #2d5a50;border-radius:30px;padding:7px 10px;font-size:9px;letter-spacing:.1em;color:#6be0c3;white-space:nowrap}}
svg{{width:100%;display:block;max-height:490px;background:#102234}}.bottom{{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:11px 20px;border-top:1px solid #21374b;color:#7f9bb5;font-size:10px;line-height:1.5}}
.legend{{display:flex;gap:13px;flex-wrap:wrap}}.legend span{{display:inline-flex;gap:5px;align-items:center}}.legend i{{display:block;width:6px;height:6px;border-radius:2px}}
@media(max-width:600px){{.top{{padding:12px}}.bottom{{padding:10px;display:block}}.legend{{margin-bottom:7px}}}}
</style></head><body>
<div class="top"><div><div class="eyebrow">SIMULATED INTERSECTION &nbsp; / &nbsp; RIGHT-HAND TRAFFIC</div><div class="title">{escape(phase_label)} <span style="color:#7897af;font-weight:400">· {escape(state_label)}</span></div></div><div class="pill">{escape(mode)} &nbsp; {remaining:.0f}s</div></div>
<svg viewBox="0 0 1000 640" role="img" aria-label="Four-way simulated intersection with moving vehicles, queues and active traffic signals">
<defs><pattern id="terrain" width="25" height="25" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".65" fill="#263e50"/></pattern><filter id="lightGlow" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="3" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
<rect width="1000" height="640" fill="#102234"/><rect width="1000" height="640" fill="url(#terrain)"/>
<g fill="#102d32" stroke="#1c4144"><rect x="70" y="63" width="242" height="94" rx="20"/><rect x="687" y="63" width="242" height="94" rx="20"/><rect x="70" y="485" width="242" height="94" rx="20"/><rect x="687" y="485" width="242" height="94" rx="20"/></g>
<g fill="#214c49" opacity=".85"><circle cx="98" cy="89" r="10"/><circle cx="125" cy="103" r="14"/><circle cx="290" cy="132" r="11"/><circle cx="708" cy="85" r="13"/><circle cx="737" cy="101" r="10"/><circle cx="903" cy="130" r="12"/><circle cx="96" cy="546" r="13"/><circle cx="124" cy="558" r="9"/><circle cx="286" cy="511" r="10"/><circle cx="707" cy="550" r="11"/><circle cx="897" cy="511" r="13"/></g>
<path d="M370 0H630V190H1000V450H630V640H370V450H0V190H370Z" fill="#314354"/>
<path d="M384 0H616V204H1000V436H616V640H384V436H0V204H384Z" fill="#1b2b3c"/>
<path d="M500 0V194M500 446V640M0 320H374M626 320H1000" stroke="#dcba6366" stroke-width="3"/>
<path d="M442 0V158M558 0V158M442 480V640M558 480V640M0 262H340M0 378H340M660 262H1000M660 378H1000" stroke="#557087" stroke-width="1.5" stroke-dasharray="12 14"/>
<g stroke="#bbd0df" stroke-width="4" opacity=".85"><path d="M387 189H496M504 451H613M370 324V433M630 207V316"/></g>
<g fill="#89a2b3" opacity=".45"><path d="M452 122l-7-10h5v-15h4v15h5z"/><path d="M548 518l-7 10h5v15h4v-15h5z"/><path d="M697 271l-10 7v-5h-15v-4h15v-5z" transform="rotate(180 685 271)"/><path d="M305 361l10-7v5h15v4h-15v5z" transform="rotate(180 317 361)"/></g>
<g stroke="#4e6679" stroke-width="1" stroke-dasharray="3 7" opacity=".22"><path d="M455 205V435M545 205V435M385 275H615M385 365H615"/></g>
<g font-family="'Segoe UI',Arial,sans-serif">{''.join(queue_badges)}</g>
{lights}
<g id="vehicles">{''.join(vehicle_markup)}</g>
<g transform="translate(942 554)" fill="#7191ab"><path d="M0-15L6 2 0-2-6 2Z" fill="#b2cfdf"/><text y="16" text-anchor="middle" font-size="10">N</text></g>
<text x="500" y="328" text-anchor="middle" font-size="10" letter-spacing="3" fill="#44627b" font-family="'Segoe UI',sans-serif">IRAQ · AI LAB</text>
</svg>
<div class="bottom"><div class="legend"><span><i style="background:#73aaff"></i>Car</span><span><i style="background:#e2cbff"></i>Motorcycle</span><span><i style="background:#f6bf66"></i>Bus</span><span><i style="background:#62cdb9"></i>Truck</span></div><span>Simulation clock {elapsed:.0f}s · Full queue counts shown in badges</span></div>
<script>
(()=>{{const current={payload};const key='iraq-traffic-poses-v2';let previous=null;try{{previous=JSON.parse(sessionStorage.getItem(key));sessionStorage.setItem(key,JSON.stringify(current));}}catch(e){{}}
const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;if(reduce||!previous||current.time<=previous.time||current.time-previous.time>5)return;
const old=new Map(previous.vehicles.map(v=>[v.key,v]));const moves=current.vehicles.map(v=>({{v,from:old.get(v.key),node:document.getElementById(v.node)}})).filter(m=>m.from&&m.node&&m.from.angle===m.v.angle);
const start=performance.now(),duration=550;function paint(now){{const t=Math.min(1,(now-start)/duration);for(const m of moves){{const x=m.from.x+(m.v.x-m.from.x)*t,y=m.from.y+(m.v.y-m.from.y)*t;m.node.setAttribute('transform',`translate(${{x}} ${{y}}) rotate(${{m.v.angle}})`);}}if(t<1)requestAnimationFrame(paint);}}requestAnimationFrame(paint);
}})();
</script></body></html>'''
