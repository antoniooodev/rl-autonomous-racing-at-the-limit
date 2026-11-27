// Render the dashboard video of the README: every frame is drawn by dashboard.html at a given time of the flying lap,
// captured by a headless Chromium and piped into ffmpeg.
//
//     cd scripts/video && npm install
//     node render_video.mjs                                   # 30 s from t = 7 s, 30 fps, outputs/video/lap.mp4
//     node render_video.mjs --from 0 --to 132.7 --out ../../outputs/video/full_lap.mp4
//     node render_video.mjs --still 30 --out ../../outputs/video/still.png
//
// Needs the lap exported by export_lap.py and ffmpeg on the PATH; CHROME_PATH picks another Chrome or Chromium.

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "..", "..");
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]]] : acc), []));
const opt = {
  data: args.data ?? "/outputs/video/nominal_limit_s12_b+0.00.json",
  from: parseFloat(args.from ?? "7"), to: parseFloat(args.to ?? "37"), fps: parseFloat(args.fps ?? "30"),
  out: path.resolve(args.out ?? path.join(REPO, "outputs/video/lap.mp4")), still: args.still,
  crf: args.crf ?? "18", scale: parseFloat(args.scale ?? "1"),
};

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".woff2": "font/woff2", ".css": "text/css" };
const server = http.createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  const file = path.join(REPO, decodeURIComponent(url.pathname));
  if (!file.startsWith(REPO) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, r));
const port = server.address().port;

const browser = await puppeteer.launch({
  headless: true,
  executablePath: process.env.CHROME_PATH || undefined,  // default: the Chrome downloaded by puppeteer
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-webgl", "--hide-scrollbars"],
  defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: opt.scale },
});
const page = await browser.newPage();
page.on("console", m => { if (m.type() === "error") console.error("page:", m.text()); });
page.on("pageerror", e => console.error("page error:", e.message));
await page.goto(`http://localhost:${port}/scripts/video/dashboard.html?data=${encodeURIComponent(opt.data)}&t=${opt.from}`);
await page.waitForFunction("window.dashboardReady === true", { timeout: 120000 });
fs.mkdirSync(path.dirname(opt.out), { recursive: true });

if (opt.still !== undefined) {
  await page.evaluate(t => window.renderFrame(t), parseFloat(opt.still));
  await page.screenshot({ path: opt.out });
  console.log(opt.out);
} else {
  const frames = Math.round((opt.to - opt.from) * opt.fps);
  const ffmpeg = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(opt.fps), "-c:v", "png", "-i", "-",
    "-vf", "scale=1920:1080:flags=lanczos,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", opt.crf,
    "-tune", "animation", "-movflags", "+faststart", opt.out], { stdio: ["pipe", "inherit", "inherit"] });
  const started = Date.now();
  for (let k = 0; k < frames; k++) {
    await page.evaluate(t => window.renderFrame(t), opt.from + k / opt.fps);
    const png = await page.screenshot({ type: "png", optimizeForSpeed: true });
    if (!ffmpeg.stdin.write(png)) await new Promise(r => ffmpeg.stdin.once("drain", r));
    if (k % 60 === 0) process.stdout.write(`\rframe ${k}/${frames} · ${((Date.now() - started) / 1000).toFixed(0)} s`);
  }
  ffmpeg.stdin.end();
  await new Promise(r => ffmpeg.on("close", r));
  console.log(`\n${opt.out}: ${frames} frames in ${((Date.now() - started) / 1000).toFixed(0)} s`);
}
await browser.close();
server.close();
