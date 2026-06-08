// 빌드 후처리: 챕터 폴더 안의 .html에서 ../images/... 같은 src를
// ../{챕터명}/images/...로 변환해 상위 경로 해석 오류로 인한 404 방지.
import { readdirSync, readFileSync, writeFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";

const publicDir = new URL("./public/", import.meta.url).pathname.replace(/^\//, "");

function* walk(dir) {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) {
      yield* walk(full);
    } else if (entry.endsWith(".html")) {
      yield full;
    }
  }
}

let count = 0;
for (const html of walk(publicDir)) {
  const rel = relative(publicDir, html);
  const parts = rel.split(sep);
  if (parts.length < 2) continue;
  const chapter = parts[0];
  if (!/^\d/.test(chapter)) continue;

  const content = readFileSync(html, "utf-8");
  const fixed = content.replace(
    /(src|href)="\.\.\/(images\/)/g,
    `$1="../${chapter}/$2`
  );
  if (fixed !== content) {
    writeFileSync(html, fixed, "utf-8");
    count++;
    console.log(`OK ${rel}`);
  }
}
console.log(`\n총 ${count}개 파일 수정`);
