#!/usr/bin/env node
// Asserts that every playable problem in src/data has a /workbench/<id>
// entry in public/sitemap.xml. Exits non-zero if any is missing.
import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dataFiles = ["src/data/problemIndex.ts", "src/data/problems.ts"].map((f) => path.join(root, f));
const sitemapPath = path.join(root, "public", "sitemap.xml");

const allProblemIds = new Set();
for (const file of dataFiles) {
  if (!existsSync(file)) continue;
  const src = readFileSync(file, "utf8");
  const objRe = /\{[^{}]*?\bid:\s*"([0-9a-zA-Z_-]+)"[^{}]*?\btier:\s*"(free|pro)"[^{}]*?\}/g;
  let m;
  while ((m = objRe.exec(src)) !== null) {
    allProblemIds.add(m[1]);
  }
}

if (allProblemIds.size === 0) {
  console.error("verify-sitemap: no problems found in src/data");
  process.exit(1);
}

const sitemap = readFileSync(sitemapPath, "utf8");
const locs = [...sitemap.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/g)].map((m) => m[1]);
const listed = new Set(
  locs
    .map((u) => u.match(/\/workbench\/([0-9a-zA-Z_-]+)\/?$/))
    .filter(Boolean)
    .map((m) => m[1])
);

const ids = [...allProblemIds].sort();
const missing = ids.filter((id) => !listed.has(id));
console.log(`verify-sitemap: sitemap lists ${locs.length} URLs; playable problems: ${ids.length} (${ids.join(", ")})`);
console.log(`verify-sitemap: playable problems present in sitemap: ${ids.length - missing.length}/${ids.length}`);
const dupes = locs.filter((u, i) => locs.indexOf(u) !== i);
if (dupes.length) console.warn(`verify-sitemap: duplicate <loc> entries: ${dupes.join(", ")}`);
if (missing.length) {
  console.error(`verify-sitemap: MISSING from public/sitemap.xml: ${missing.map((id) => `/workbench/${id}`).join(", ")}`);
  process.exit(1);
}
console.log("verify-sitemap: OK");
