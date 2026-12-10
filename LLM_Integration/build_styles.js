// Bundles assets/css/*.css into one minified file that the Streamlit app loads.
// Usage: node build_styles.js   (no dependencies)
const fs = require("fs");
const path = require("path");

const srcDir = path.join(__dirname, "assets", "css");
const outFile = path.join(__dirname, "assets", "chat.min.css");

const minify = (css) =>
  css
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\s+/g, " ")
    .replace(/\s*([{}:;,>])\s*/g, "$1")
    .replace(/;}/g, "}")
    .trim();

const files = fs.readdirSync(srcDir).filter((f) => f.endsWith(".css")).sort();
if (files.length === 0) {
  console.error(`No CSS files found in ${srcDir}`);
  process.exit(1);
}

const bundle = files.map((f) => minify(fs.readFileSync(path.join(srcDir, f), "utf8"))).join("\n");
fs.writeFileSync(outFile, bundle + "\n");
console.log(`Built ${path.relative(__dirname, outFile)} from ${files.length} files (${bundle.length} bytes)`);
