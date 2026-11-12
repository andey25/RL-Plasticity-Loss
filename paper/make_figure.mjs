import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sharp = require("sharp");

const here = path.dirname(fileURLToPath(import.meta.url));
const csvPath = path.join(here, "..", "results", "long_combined", "adaptation.csv");
const lines = fs.readFileSync(csvPath, "utf8").trim().split(/\r?\n/);
const headers = lines.shift().split(",");
const rows = lines.map((line) => {
  const values = line.split(",");
  return Object.fromEntries(headers.map((header, index) => [header, values[index]]));
});

const methods = ["no_reset", "hard_reset", "gradual_no_kl", "joint_kl_reset"];
const labels = {
  no_reset: "No reset",
  hard_reset: "Hard reset",
  gradual_no_kl: "Gradual, no KL",
  joint_kl_reset: "Joint KL + reset",
};
const colors = {
  no_reset: "#1f77b4",
  hard_reset: "#ff7f0e",
  gradual_no_kl: "#2ca02c",
  joint_kl_reset: "#d62728",
};

const W = 900, H = 540;
const left = 78, right = 20, top = 78, bottom = 58;
const plotW = W - left - right, plotH = H - top - bottom;
const sx = (value) => left + (Number(value) / 61440) * plotW;
const sy = (value) => top + plotH - (Number(value) / 500) * plotH;

function stats(method) {
  const selected = rows.filter((row) => row.method === method);
  const steps = [...new Set(selected.map((row) => Number(row.b_training_step)))].sort((a, b) => a - b);
  return steps.map((step) => {
    const values = selected.filter((row) => Number(row.b_training_step) === step).map((row) => Number(row.mean_return));
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
    return { step, mean, sem: Math.sqrt(variance / values.length) };
  });
}

const parts = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`,
  `<rect width="100%" height="100%" fill="white"/>`,
  `<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:18px}.axis{font-size:21px}.legend{font-size:18px}</style>`];

for (const tick of [0, 100, 200, 300, 400, 500]) {
  const y = sy(tick);
  parts.push(`<line x1="${left}" y1="${y}" x2="${W-right}" y2="${y}" stroke="#d9d9d9" stroke-width="1"/>`);
  parts.push(`<text class="tick" x="${left-12}" y="${y+6}" text-anchor="end">${tick}</text>`);
}
for (const tick of [0, 15000, 30000, 45000, 60000]) {
  const x = sx(tick);
  parts.push(`<line x1="${x}" y1="${top}" x2="${x}" y2="${top+plotH}" stroke="#e7e7e7" stroke-width="1"/>`);
  parts.push(`<text class="tick" x="${x}" y="${top+plotH+28}" text-anchor="middle">${tick === 0 ? "0" : `${tick/1000}k`}</text>`);
}
parts.push(`<line x1="${left}" y1="${top}" x2="${left}" y2="${top+plotH}" stroke="#222" stroke-width="1.5"/>`);
parts.push(`<line x1="${left}" y1="${top+plotH}" x2="${W-right}" y2="${top+plotH}" stroke="#222" stroke-width="1.5"/>`);

methods.forEach((method, methodIndex) => {
  const values = stats(method);
  const upper = values.map((point) => `${sx(point.step)},${sy(Math.min(500, point.mean + point.sem))}`).join(" ");
  const lower = [...values].reverse().map((point) => `${sx(point.step)},${sy(Math.max(0, point.mean - point.sem))}`).join(" ");
  parts.push(`<polygon points="${upper} ${lower}" fill="${colors[method]}" fill-opacity="0.13"/>`);
  const line = values.map((point) => `${sx(point.step)},${sy(point.mean)}`).join(" ");
  parts.push(`<polyline points="${line}" fill="none" stroke="${colors[method]}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>`);
  const lx = left + methodIndex * 197;
  parts.push(`<line x1="${lx}" y1="30" x2="${lx+32}" y2="30" stroke="${colors[method]}" stroke-width="5"/>`);
  parts.push(`<text class="legend" x="${lx+40}" y="36">${labels[method]}</text>`);
});

parts.push(`<text class="axis" x="${left+plotW/2}" y="${H-7}" text-anchor="middle">Task-B transitions</text>`);
parts.push(`<text class="axis" x="20" y="${top+plotH/2}" text-anchor="middle" transform="rotate(-90 20 ${top+plotH/2})">Deterministic return</text>`);
parts.push(`</svg>`);

const svg = Buffer.from(parts.join("\n"));
await sharp(svg).png().toFile(path.join(here, "adaptation_mean.png"));
