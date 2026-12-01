import { copyFile, mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.dirname(fileURLToPath(import.meta.url));
const apiUrl = (process.env.JELLYDUB_API_URL || "https://desktop-6lhrq47.tailebdbc2.ts.net:8443").trim().replace(/\/$/, "");
if (apiUrl) {
  let url;
  try { url = new URL(apiUrl); } catch { throw new Error("JELLYDUB_API_URL must be an HTTPS URL."); }
  if (url.protocol !== "https:" || url.username || url.password || url.search || url.hash) {
    throw new Error("JELLYDUB_API_URL must use HTTPS without credentials, query parameters or fragments.");
  }
}
const output = path.join(root, "dist");
await mkdir(output, { recursive: true });
for (const name of ["index.html", "app.js", "styles.css", "favicon.svg", "admin.html", "admin.js", "admin.css"]) {
  await copyFile(path.join(root, name), path.join(output, name));
}
await writeFile(path.join(output, "config.js"),
  `window.JELLYDUB_CONFIG = Object.freeze(${JSON.stringify({ apiUrl, hosted: true })});\n`);
console.log("JellyDub frontend built in web/dist");
