// Quartz v5의 obsidian-flavored-markdown 플러그인이 mermaid에 강제 주입하는
// themeVariables를 제거. 사용자가 markdown에 정의한 classDef 색상이 살아남도록.
import { readFileSync, writeFileSync, existsSync } from "node:fs";

const file = ".quartz/plugins/obsidian-flavored-markdown/dist/index.js";
if (!existsSync(file)) {
  console.log("patch-mermaid: 대상 파일 없음 (정상 가능, plugin 미설치 상태)");
  process.exit(0);
}

const content = readFileSync(file, "utf-8");
const patched = content.replace(
  /theme:a\?"dark":"base",themeVariables:\{[^}]+\}/,
  `theme:a?"dark":"default"`
);

if (patched === content) {
  console.log("patch-mermaid: 이미 패치됨 또는 패턴 변경됨");
} else {
  writeFileSync(file, patched, "utf-8");
  console.log("patch-mermaid: themeVariables 제거 완료");
}
