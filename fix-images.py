"""빌드 후처리: ../images/... 같은 PNG src를 챕터명 포함 경로로 변환."""
import re
from pathlib import Path

public = Path(r"C:\Users\ms211\quartz-ml\public")
count = 0
for html in public.rglob("*.html"):
    rel = html.relative_to(public)
    parts = rel.parts
    if len(parts) < 2:
        continue
    chapter = parts[0]
    if not chapter[0].isdigit():
        continue
    content = html.read_text(encoding="utf-8")
    new = re.sub(
        r'(src|href)="\.\./(images/)',
        rf'\1="../{chapter}/\2',
        content,
    )
    if new != content:
        html.write_text(new, encoding="utf-8")
        count += 1
        print(f"OK {rel}")
print(f"\n총 {count}개 파일 수정")
