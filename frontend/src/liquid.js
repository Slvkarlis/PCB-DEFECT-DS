// liquid-type (taste-skill moment, ported to a React hook): a large headline ripples like type seen through
// water where the pointer crosses it, and settles back to crisp text within about a second. One SVG
// displacement filter, applied only while the ripple is alive. Reduced motion and touch: plain type.
import { useEffect } from "react";

let uid = 0;
export function useLiquidType(ref, strength = 0.9) {
  useEffect(() => {
    const type = ref.current;
    if (!type) return;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const coarse = matchMedia("(pointer: coarse)").matches;
    if (reduced || coarse || typeof SVGFEDisplacementMapElement === "undefined") return;
    const ns = "http://www.w3.org/2000/svg", id = `lt-${++uid}`;
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", "0"); svg.setAttribute("height", "0"); svg.setAttribute("aria-hidden", "true");
    svg.style.cssText = "position:absolute;pointer-events:none";
    svg.innerHTML = `<filter id="${id}" x="-5%" y="-20%" width="110%" height="140%" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency="0.006 0.013" numOctaves="1" seed="7"/><feDisplacementMap in="SourceGraphic" scale="0" xChannelSelector="R" yChannelSelector="G"/></filter>`;
    document.body.append(svg);
    const turb = svg.querySelector("feTurbulence"), disp = svg.querySelector("feDisplacementMap");
    let energy = 0, raf = 0, on = false, lx = 0, ly = 0, has = false, t0 = 0, px = 0.5;
    const apply = () => {
      const sc = Math.min(44, energy) * strength;
      if (sc < 0.6) { if (on) { type.style.filter = ""; on = false; } return false; }
      disp.setAttribute("scale", sc.toFixed(1));
      turb.setAttribute("baseFrequency", `${(0.006 + (px - 0.5) * 0.002).toFixed(4)} ${(0.013 + Math.sin(t0 / 700) * 0.003).toFixed(4)}`);
      if (!on) { type.style.filter = `url(#${id})`; on = true; }
      return true;
    };
    const tick = now => { raf = 0; t0 = now; energy *= 0.93; if (apply()) raf = requestAnimationFrame(tick); else energy = 0; };
    const move = e => {
      const r = type.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      if (x < -r.width * .04 || x > r.width * 1.04 || y < -r.height * .2 || y > r.height * 1.2) { has = false; return; }
      px = Math.min(1, Math.max(0, x / r.width));
      if (has) energy = Math.min(44, energy + Math.min(9, Math.hypot(e.clientX - lx, e.clientY - ly) * 0.3) * 0.8);
      lx = e.clientX; ly = e.clientY; has = true;
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const leave = () => { has = false; };
    type.addEventListener("pointermove", move, { passive: true });
    type.addEventListener("pointerleave", leave);
    return () => { type.removeEventListener("pointermove", move); type.removeEventListener("pointerleave", leave); if (raf) cancelAnimationFrame(raf); type.style.filter = ""; svg.remove(); };
  }, [ref, strength]);
}
