// How well do two boxes agree, and which of many boxes should stay?

/** Boxes are { x, y, w, h }. Shared area divided by the area that either of them covers. */
export function iou(a, b) {
  const wide = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)), tall = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)), shared = wide * tall, all = a.w * a.h + b.w * b.h - shared;
  return all > 0 ? shared / all : 0;
}
/** Non-maximum suppression: keep the surest box, drop those of the same kind that overlap it too much, repeat. */
export function suppress(boxes, cut) {
  const left = boxes.map((b, i) => i).sort((i, j) => boxes[j].score - boxes[i].score), kept = [], dropped = new Map();
  while (left.length) { const best = left.shift(); kept.push(best); for (let i = left.length - 1; i >= 0; i -= 1) if (boxes[left[i]].kind === boxes[best].kind && iou(boxes[left[i]], boxes[best]) > cut) dropped.set(left.splice(i, 1)[0], best); }
  return { kept, dropped };
}
